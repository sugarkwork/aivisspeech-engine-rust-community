use std::{path::Path, sync::OnceLock};

use crate::Result;

type Resample<T> = unsafe extern "C" fn(*const T, usize, u32, *mut T, usize, u32, u32, *mut usize) -> i32;
type Pitch = unsafe extern "C" fn(*const f64, usize, i32, f64, *mut f64, usize, *mut usize) -> i32;

struct AudioDsp {
    _library: libloading::Library,
    resample: Resample<f64>,
    resample_f32: Resample<f32>,
    pitch: Pitch,
}

impl AudioDsp {
    fn load(path: &Path) -> Result<Self> {
        let path = path.canonicalize()?;
        // The loader is only directed by the local operator's startup configuration.
        #[cfg(windows)]
        let library = unsafe {
            // Resolve the shared SoXR dependency from the configured DLL's directory.
            const DLL_LOAD_DIR: u32 = 0x100;
            const DEFAULT_DIRS: u32 = 0x1000;
            libloading::os::windows::Library::load_with_flags(path, DLL_LOAD_DIR | DEFAULT_DIRS)?
        }.into();
        #[cfg(not(windows))]
        let library = unsafe { libloading::Library::new(path)? };
        let library: libloading::Library = library;
        // The exported C functions have the signatures declared in native-dsp/bridge.cpp.
        let resample = unsafe { *library.get(b"aivis_resample_f64\0")? };
        let pitch = unsafe { *library.get(b"aivis_pitch\0")? };
        let resample_f32 = unsafe { *library.get(b"aivis_resample_f32\0")? };
        Ok(Self { _library: library, resample, resample_f32, pitch })
    }
}

fn backend() -> Result<Option<&'static AudioDsp>> {
    static DSP: OnceLock<std::result::Result<Option<AudioDsp>, String>> = OnceLock::new();
    let backend = DSP.get_or_init(|| {
        std::env::var_os("AIVIS_RS_AUDIO_DSP").map(|path| AudioDsp::load(Path::new(&path)).map_err(|error| error.to_string())).transpose()
    });
    backend.as_ref().map(Option::as_ref).map_err(|error| error.clone().into())
}

pub(crate) fn resample(samples: &[f64], rate: u32, output_rate: u32, channels: usize) -> Result<Option<Vec<f64>>> {
    let Some(dsp) = backend()? else { return Ok(None) };
    convert(dsp.resample, samples, rate, output_rate, channels).map(Some)
}

pub(super) fn resample_f32(samples: &[f32], rate: u32, output_rate: u32) -> Result<Option<Vec<f32>>> {
    let Some(dsp) = backend()? else { return Ok(None) };
    convert(dsp.resample_f32, samples, rate, output_rate, 1).map(Some)
}

fn convert<T: Copy + Default>(call: Resample<T>, samples: &[T], rate: u32,
    output_rate: u32, channels: usize) -> Result<Vec<T>>
{
    if rate == 0 || output_rate == 0 || !matches!(channels, 1 | 2) || !samples.len().is_multiple_of(channels) {
        return Err("invalid resampling dimensions".into());
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let frames = samples.len() / channels;
    let capacity = ((frames as u64).checked_mul(u64::from(output_rate)).ok_or("resample size")?
        .div_ceil(u64::from(rate)) + 4) as usize;
    let size = capacity.checked_mul(channels).filter(|&n| n <= 32 * 1024 * 1024).ok_or("resample size")?;
    let mut output = vec![T::default(); size];
    let mut written = 0;
    // Both buffers have the declared number of interleaved frames, and are disjoint.
    let code = unsafe {
        call(samples.as_ptr(), frames, rate, output.as_mut_ptr(), capacity,
             output_rate, channels as u32, &mut written)
    };
    if code != 0 || written > capacity {
        return Err("SoXR resampling failed".into());
    }
    output.truncate(written * channels);
    Ok(output)
}

pub(super) fn pitch(samples: &[f32], factor: f64, rate: u32) -> Result<Vec<f32>> {
    let dsp = backend()?.ok_or("pitch requires an AIVIS_RS_AUDIO_DSP library")?;
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let input: Vec<f64> = samples.iter().map(|sample| f64::from(*sample)).collect();
    let capacity = input.len() + (rate as usize).div_ceil(200) + 2;
    let mut output = vec![0.0; capacity];
    let mut written = 0;
    // The WORLD bridge receives lengths for both initialized buffers.
    let code = unsafe {
        (dsp.pitch)(input.as_ptr(), input.len(), rate as i32, factor, output.as_mut_ptr(), capacity, &mut written)
    };
    if code != 0 || written > capacity {
        return Err("WORLD pitch adjustment failed".into());
    }
    output.truncate(written);
    Ok(output.into_iter().map(|x| x as f32).collect())
}
