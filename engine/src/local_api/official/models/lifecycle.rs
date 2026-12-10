use super::{
    BTreeMap, Model, Models, Path, PathBuf, Value, download, fs, http_download, is_aivmx, latest,
    load_file, no_link, parse_row, row_from_manifest, uuid, validate_directory, write_atomic,
};
use crate::voice_bank::VoiceBank;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    cmp::Ordering,
    io::Read,
    sync::{Arc, mpsc},
    time::{Duration, Instant, SystemTime},
};

const CACHE_NAME: &str = "aivm_infos_cache.json";
const CACHE_SCHEMA: u32 = 1;
const CACHE_MAX: u64 = 128 * 1024 * 1024;
const SCAN_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(super) struct Stamp {
    modified: SystemTime,
    size: u64,
}

impl Stamp {
    pub(super) fn read(path: &Path) -> std::io::Result<Self> {
        no_link(path)?;
        let metadata = fs::metadata(path)?;
        if !metadata.is_file() {
            return Err(std::io::Error::other("expected a regular file"));
        }
        Ok(Self { modified: metadata.modified()?, size: metadata.len() })
    }
}

#[derive(Deserialize, PartialEq, Serialize)]
struct Entry {
    stamp: Stamp,
    manifest: Value,
}

#[derive(Default, Deserialize, PartialEq, Serialize)]
struct Cache {
    schema: u32,
    defaults: Vec<String>,
    versions: BTreeMap<String, String>,
    files: BTreeMap<PathBuf, Entry>,
}

#[derive(Deserialize)]
struct DefaultModels {
    aivm_models: Vec<DefaultModel>,
}

#[derive(Deserialize)]
struct DefaultModel {
    model_uuid: String,
    latest_version: String,
}

#[derive(Deserialize)]
struct Rules {
    rules: Vec<Rule>,
}

#[derive(Deserialize)]
struct Rule {
    model_uuid: String,
    #[serde(default)]
    version_specifiers: Option<Vec<String>>,
}

type Rows = BTreeMap<String, Model>;

struct Scan {
    rows: Rows,
    versions: BTreeMap<String, String>,
}

pub(super) struct Lifecycle {
    directory: PathBuf,
    pinned: Option<PathBuf>,
    preferred: Option<PathBuf>,
    pub(super) defaults: Vec<String>,
    pub(super) versions: BTreeMap<String, String>,
    cache: Arc<Cache>,
    interval: Duration,
    next_scan: Instant,
    revision: u64,
    pending: Option<(u64, mpsc::Receiver<std::io::Result<Scan>>)>,
}

impl Lifecycle {
    pub(super) fn open(models: &mut Models, voice: &mut VoiceBank) -> crate::Result<()> {
        let directory = models.directory.clone().ok_or("model lifecycle needs a managed directory")?;
        let endpoint = std::env::var("AIVIS_RS_AIVISHUB_API")
            .map_err(|_| "model lifecycle requires an explicit AIVIS_RS_AIVISHUB_API")?;
        let endpoint = endpoint.trim_end_matches('/');
        let uri: ureq::http::Uri = endpoint.parse()?;
        if !matches!(uri.scheme_str(), Some("http" | "https"))
            || uri.host().is_none()
            || uri.authority().is_some_and(|a| a.as_str().contains('@'))
            || uri.query().is_some()
            || endpoint.contains('#')
        {
            return Err("invalid AIVIS_RS_AIVISHUB_API base URL".into());
        }
        let interval = match std::env::var("AIVIS_RS_MODEL_SCAN_INTERVAL_MS").ok() {
            Some(value) => {
                let millis: u64 = value.parse()?;
                if !(250..=86_400_000).contains(&millis) {
                    return Err("model scan interval must be between 250 ms and one day".into());
                }
                Duration::from_millis(millis)
            }
            None => SCAN_INTERVAL,
        };
        let preferred = voice.default_path().map(Path::to_owned);
        let pinned = preferred.as_ref().filter(|p| p.parent() != Some(&directory)).cloned();
        let saved = load_cache(&directory);
        let warm = saved.is_some();
        let cache = saved.unwrap_or_default();
        let mut state = Self {
            defaults: cache.defaults.clone(),
            versions: cache.versions.clone(),
            cache: Arc::new(cache),
            directory,
            pinned,
            preferred,
            interval,
            next_scan: Instant::now(),
            revision: 0,
            pending: None,
        };
        let rows = scan_rows(&state.directory, state.pinned.as_deref(), &state.cache)?;
        state.apply_rows(models, voice, rows);

        for rule in fetch_rules(endpoint) {
            let id = &rule.model_uuid;
            let Some(row) = models.rows.get(id) else { continue };
            if row.path.parent() != Some(&state.directory) {
                continue;
            }
            let version = row.manifest["version"].as_str().unwrap_or_default();
            if rule.version_specifiers.as_ref().is_none_or(|specs| rule_matches(version, specs))
                && let Err(error) = models.remove(voice, id, true)
            {
                eprintln!("could not remove model {id} under Hub rule: HTTP {}", error.status);
            }
        }
        let defaults = fetch_defaults(endpoint);
        for default in &defaults {
            let id = default.model_uuid.as_str();
            let version = default.latest_version.as_str();
            if let Some(row) = models.rows.get(id)
                && (row.path.parent() != Some(&state.directory)
                    || !super::is_newer(version, row.manifest["version"].as_str().unwrap_or_default()))
            {
                continue;
            }
            let url = format!("{endpoint}/aivm-models/{id}/download?model_type=AIVMX");
            if let Err(error) = download(&url).and_then(|bytes| models.install(voice, &bytes, Some((id, version)))) {
                eprintln!("could not install or update default model {id}: HTTP {}", error.status);
            }
        }
        state.defaults = defaults.into_iter().map(|model| model.model_uuid).collect();
        if !warm {
            state.versions = lookup_versions(&models.rows);
        }
        state.bind_legacy(models, voice, false);
        state.persist(models);
        state.next_scan = Instant::now() + state.interval.min(Duration::from_secs(1));
        models.lifecycle = Some(state);
        Ok(())
    }

    fn apply_rows(&self, models: &mut Models, voice: &mut VoiceBank, rows: Rows) {
        let legacy_changed = models.rows.iter().any(|(id, row)| {
            voice.default_path() == Some(&row.path) && rows.get(id).is_none_or(|next| next.stamp != row.stamp)
        });
        for (id, row) in &models.rows {
            if row.key != "voice" && rows.get(id).is_none_or(|new| new.path != row.path || new.stamp != row.stamp) {
                voice.forget_managed(&row.key);
            }
        }
        for row in rows.values().filter(|row| row.key != "voice") {
            voice.add_managed(&row.key, &row.path);
        }
        models.rows = rows;
        self.bind_legacy(models, voice, legacy_changed);
    }

    fn bind_legacy(&self, models: &Models, voice: &mut VoiceBank, changed: bool) {
        let mut ordered: Vec<_> = models.rows.iter().map(|(id, row)| (id.as_str(), row)).collect();
        self.sort_rows(&mut ordered);
        let target = ordered.iter().find(|(_, row)| Some(&row.path) == self.preferred.as_ref())
            .or_else(|| ordered.first()).map(|(_, row)| row.path.as_path());
        if changed || voice.default_path() != target {
            voice.forget_managed("voice");
            if let Some(target) = target {
                voice.add_managed("voice", target);
            }
        }
    }

    pub(super) fn sort_rows(&self, rows: &mut [(&str, &Model)]) {
        rows.sort_by(|(left_id, left), (right_id, right)| {
            let priority = |id: &str| self.defaults.iter().position(|item| item == id).unwrap_or(usize::MAX);
            priority(left_id).cmp(&priority(right_id))
                .then_with(|| left.manifest["name"].as_str().cmp(&right.manifest["name"].as_str()))
                .then_with(|| left_id.cmp(right_id))
        });
    }

    pub(super) fn changed(&mut self, models: &Models, voice: &mut VoiceBank) {
        self.revision = self.revision.wrapping_add(1);
        self.next_scan = Instant::now();
        self.bind_legacy(models, voice, false);
        self.persist(models);
    }

    fn persist(&mut self, models: &Models) {
        self.versions.retain(|id, _| models.rows.contains_key(id));
        let next = Cache {
            schema: CACHE_SCHEMA,
            defaults: self.defaults.clone(),
            versions: self.versions.clone(),
            files: models.rows.values().filter_map(|row| Some((
                row.path.clone(),
                Entry { stamp: row.stamp?, manifest: row.manifest.clone() },
            ))).collect(),
        };
        if *self.cache == next {
            return;
        }
        if let Err(error) = persist_cache(&self.directory, &next) {
            eprintln!("could not persist AIVM metadata cache: {error}");
            return;
        }
        self.cache = Arc::new(next);
    }

    pub(super) fn tick(&mut self, models: &mut Models, voice: &mut VoiceBank) {
        if let Some((revision, receiver)) = self.pending.take() {
            match receiver.try_recv() {
                Ok(Ok(scan)) if revision == self.revision => {
                    let still_current = scan.rows.values().all(|row| Stamp::read(&row.path).ok() == row.stamp);
                    if still_current {
                        self.versions = scan.versions;
                        self.apply_rows(models, voice, scan.rows);
                        self.persist(models);
                    } else {
                        self.next_scan = Instant::now();
                    }
                }
                Ok(Err(error)) => eprintln!("could not rescan AIVM models: {error}"),
                Err(mpsc::TryRecvError::Empty) => self.pending = Some((revision, receiver)),
                Ok(Ok(_)) | Err(mpsc::TryRecvError::Disconnected) => (),
            }
        }
        if self.pending.is_some() || Instant::now() < self.next_scan {
            return;
        }
        let directory = self.directory.clone();
        let pinned = self.pinned.clone();
        let cache = Arc::clone(&self.cache);
        let (sender, receiver) = mpsc::sync_channel(1);
        match std::thread::Builder::new().name("aivm-rescan".into()).spawn(move || {
            let result = scan_rows(&directory, pinned.as_deref(), &cache).map(|rows| {
                let versions = lookup_versions(&rows);
                Scan { rows, versions }
            });
            let _ = sender.send(result);
        }) {
            Ok(_) => self.pending = Some((self.revision, receiver)),
            Err(error) => eprintln!("could not start AIVM scan: {error}"),
        }
        self.next_scan = Instant::now() + self.interval;
    }
}

fn load_cache(directory: &Path) -> Option<Cache> {
    let file = directory.join(CACHE_NAME);
    let stamp = Stamp::read(&file).ok()?;
    if stamp.size > CACHE_MAX {
        return None;
    }
    let mut bytes = Vec::with_capacity(stamp.size as usize);
    fs::File::open(file).ok()?.take(CACHE_MAX + 1).read_to_end(&mut bytes).ok()?;
    let cache: Cache = serde_json::from_slice(&bytes).ok()?;
    (cache.schema == CACHE_SCHEMA && bytes.len() as u64 <= CACHE_MAX).then_some(cache)
}

fn persist_cache(directory: &Path, cache: &Cache) -> std::io::Result<()> {
    validate_directory(directory)?;
    let file = directory.join(CACHE_NAME);
    match no_link(&file) {
        Ok(()) => (),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    let bytes = serde_json::to_vec(cache)?;
    if bytes.len() as u64 > CACHE_MAX {
        return Err(std::io::Error::other("AIVM metadata cache exceeds its size limit"));
    }
    write_atomic(directory, &file, &bytes)
}

fn scan_rows(directory: &Path, pinned: Option<&Path>, cache: &Cache) -> std::io::Result<Rows> {
    validate_directory(directory)?;
    let mut files = fs::read_dir(directory)?
        .filter_map(|entry| entry.ok().map(|e| e.path())).filter(|p| is_aivmx(p)).collect::<Vec<_>>();
    files.sort();
    if let Some(path) = pinned {
        files.insert(0, path.to_owned());
    }
    let mut rows = BTreeMap::new();
    for file in files {
        if rows.len() >= 16 {
            break;
        }
        let Some((id, mut row)) = scan_file(&file, cache) else { continue };
        if rows.contains_key(&id) || super::collision(&rows, &id, &row) {
            continue;
        }
        if pinned == Some(file.as_path()) {
            row.key = "voice".into();
        }
        rows.insert(id, row);
    }
    Ok(rows)
}

fn scan_file(file: &Path, cache: &Cache) -> Option<(String, Model)> {
    let stamp = Stamp::read(file).ok()?;
    if stamp.size == 0 || stamp.size > super::MODEL_MAX {
        return None;
    }
    let cached = cache.files.get(file).filter(|entry| entry.stamp == stamp).and_then(|entry| {
        let catalog = crate::aivmx_metadata::catalog_from_manifest(&entry.manifest).ok()?;
        row_from_manifest(entry.manifest.clone(), file, stamp.size, catalog).ok()
    });
    let (id, mut row) = match cached {
        Some(row) => row,
        None => parse_row(&load_file(file).ok()?, file).ok()?,
    };
    if Stamp::read(file).ok()? != stamp {
        return None;
    }
    row.stamp = Some(stamp);
    Some((id, row))
}

fn lookup_versions(rows: &Rows) -> BTreeMap<String, String> {
    std::thread::scope(|scope| {
        let work = rows.keys().map(|id| (id, scope.spawn(move || latest(id)))).collect::<Vec<_>>();
        work.into_iter().filter_map(|(id, worker)| {
            worker.join().ok()?.map(|(version, _)| (id.clone(), version))
        }).collect()
    })
}

fn fetch_config<T: DeserializeOwned>(endpoint: &str, path: &str) -> Option<T> {
    let uri = format!("{endpoint}/aivisspeech/{path}").parse().ok()?;
    let bytes = http_download(uri, 1024 * 1024, 10).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn fetch_defaults(endpoint: &str) -> Vec<DefaultModel> {
    let mut models = fetch_config::<DefaultModels>(endpoint, "default-models")
        .map(|payload| payload.aivm_models)
        .filter(|models| models.iter().all(|m| uuid(&m.model_uuid)))
        .unwrap_or_else(|| {
            eprintln!("could not fetch default AIVM model configuration; using the 1.3.1 fallback");
            [
                ("22e8ed77-94fe-4ef2-871f-a86f94e9a579", "1.1.0"),
                ("a59cb814-0083-4369-8542-f51a29e72af7", "1.2.0"),
            ].into_iter().map(|(id, version)| DefaultModel { model_uuid: id.into(), latest_version: version.into() }).collect()
        });
    for model in &mut models {
        model.model_uuid.make_ascii_lowercase();
    }
    models
}

fn fetch_rules(endpoint: &str) -> Vec<Rule> {
    let mut rules = fetch_config::<Rules>(endpoint, "forced-removal-rules")
        .map(|payload| payload.rules)
        .filter(|rules| rules.iter().all(|rule| uuid(&rule.model_uuid)))
        .unwrap_or_else(|| {
            eprintln!("could not fetch forced AIVM removal rules; using the 1.3.1 fallback");
            [
                ("a59cb814-0083-4369-8542-f51a29e72af7", Some(vec!["<1.1.0".into()])),
                ("1e5ae2f1-b3bc-4d90-b618-d891a3d7383b", None),
                ("4cf3e1d8-5583-41a9-a554-b2d2cda2c569", None),
            ].into_iter().map(|(id, version_specifiers)| Rule { model_uuid: id.into(), version_specifiers }).collect()
        });
    for rule in &mut rules {
        rule.model_uuid.make_ascii_lowercase();
    }
    rules
}

fn rule_matches(version: &str, specs: &[String]) -> bool {
    specs.iter().all(|spec| {
        let (operator, target) = ["<=", ">=", "==", "!=", "<", ">"].into_iter()
            .find_map(|op| spec.strip_prefix(op).map(|target| (op, target)))
            .unwrap_or(("==", spec.as_str()));
        let Some(order) = super::compare_versions(version, target) else {
            return false;
        };
        match operator {
            "<=" => order != Ordering::Greater,
            ">=" => order != Ordering::Less,
            "!=" => order != Ordering::Equal,
            "<" => order == Ordering::Less,
            ">" => order == Ordering::Greater,
            _ => order == Ordering::Equal,
        }
    })
}
