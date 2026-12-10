use super::{Result, dictionary_command, invalid};
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Stdio},
};

const MAX_GRAPH: u64 = 64 * 1024 * 1024;
const MAX_NJD: u64 = 4 * 1024 * 1024;

pub(super) struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Worker {
    pub(super) fn start(exe: &Path, dictionary: &Path, users: Option<&str>) -> Result<Self> {
        let mut child = dictionary_command(exe, dictionary, "--acoustic-worker", users)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
        let input = child.stdin.take().expect("piped stdin");
        let output = BufReader::new(child.stdout.take().expect("piped stdout"));
        let mut worker = Self { child, input, output };
        let mut marker = Vec::new();
        (&mut worker.output).take(32).read_until(b'\n', &mut marker)?;
        if marker != b"aivis-lattice-1\n" {
            return Err(invalid("unsupported acoustic worker").into());
        }
        Ok(worker)
    }

    pub(super) fn call(&mut self, mode: u8, input: &[u8]) -> Result<Vec<u8>> {
        let length = u32::try_from(input.len())?.to_le_bytes();
        self.input.write_all(&[mode, length[0], length[1], length[2], length[3]])?;
        self.input.write_all(input)?;
        self.input.flush()?;
        let maximum = if mode == 1 { MAX_GRAPH } else { MAX_NJD };
        let mut output = Vec::new();
        loop {
            let previous = output.len();
            let limit = maximum.saturating_sub(previous as u64);
            let n = (&mut self.output).take(limit).read_until(b'\n', &mut output)?;
            let line = &output[previous..];
            if n == 0 || !line.ends_with(b"\n") {
                return Err(invalid("truncated or oversized acoustic worker response").into());
            }
            if line.starts_with(b"!") {
                if line != b"!0\n" {
                    return Err(invalid("acoustic worker rejected input").into());
                }
                output.truncate(previous);
                return Ok(output);
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Wait before dropping the dictionary registration that owns mapped files.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
