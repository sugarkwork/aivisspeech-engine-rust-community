//! Standalone native OpenJTalk graph transport and tsqyomi candidate boundary projection.
//! The helper is pinned local software; paths are not configurable from HTTP.
use super::{Result, invalid};
use serde::Serialize;
use std::{
    collections::{HashMap,HashSet}, fs, io::Write, path::{Path,PathBuf},
    process::{Command,Stdio}, sync::atomic::{AtomicU64,Ordering},
};

#[derive(Debug)]
struct Node {
    span: Option<[usize;2]>, status: u8, word_cost: i32,
    pos: u16, left: u16, right:u16, dictionary: u8,
    surface:String, feature:String,
}
#[derive(Default)]
struct Graph {
    text:String, nodes:Vec<Node>, edges:Vec<(usize,usize,i32)>, best:Vec<usize>,
}
impl Graph {
    // Baseline for the candidate path, before any selected-feature replacement.
    // Blank rows don't go to NJD; a blank between numbers also breaks digit chaining.
    fn default_features(&self) -> Vec<String> {
        let mut result=Vec::new();
        let mut previous_was_number=false;
        let mut number_space=false;
        for n in self.best.iter().map(|&id| &self.nodes[id]).filter(|n| n.status<=1) {
            let mut columns:Vec<_>=n.feature.split(',').collect();
            if columns.starts_with(&["\u{8a18}\u{53f7}","\u{7a7a}\u{767d}"]) {
                number_space=previous_was_number;
                continue;
            }
            let is_number=columns.starts_with(&["\u{540d}\u{8a5e}","\u{6570}"]);
            if number_space && is_number {
                if columns.len()==11 { columns.push("0"); }
                else if columns.len()>11 { columns[11]="0"; }
            }
            result.push(format!("{},{}",n.surface,columns.join(",")));
            previous_was_number=is_number;
            number_space=false;
        }
        result
    }
}
#[derive(Serialize)]
pub struct Candidate {
    node_id:usize, char_span:[usize;2], surface:String, feature:String, pronunciation:String,
    pos_id:u16,left_id:u16,right_id:u16,word_cost:i32,dictionary_index:u8,
    is_unknown:bool,is_ignored:bool,left_boundary_cost:i64,right_boundary_cost:i64,
    right_link_cost:i64,boundary_cost:i64,
}
#[derive(Serialize)]
pub struct Projection {
    pub normalized_text:String,
    pub candidates:Vec<Candidate>,
    pub connections:Vec<(usize,usize,i32)>,
}

fn unhex(s:&str)->Result<String> {
    if !s.is_ascii() || s.len()%2!=0 {return Err(invalid("bad graph hex field").into());}
    let mut out=Vec::with_capacity(s.len()/2);
    for i in (0..s.len()).step_by(2) {out.push(u8::from_str_radix(&s[i..i+2],16)?);}
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn parse(raw:&[u8])->Result<Graph> {
    let body=std::str::from_utf8(raw)?;
    let mut g=Graph::default();
    let mut lines=body.lines();
    let first=lines.next().and_then(|l|l.strip_prefix("S\t")).ok_or_else(||invalid("missing graph sentence"))?;
    g.text=unhex(first)?;
    let byte_to_char:HashMap<usize,usize>=g.text.char_indices().map(|(b,_)|b)
        .chain(std::iter::once(g.text.len())).enumerate().map(|(c,b)|(b,c)).collect();
    for l in lines {
        let f:Vec<_>=l.split('\t').collect();
        match f.as_slice() {
            ["G",id,stat,start,len,wcost,_cost,pos,left,right,dict,surface,feat] => {
                if id.parse::<usize>()?!=g.nodes.len(){return Err(invalid("noncontiguous node ID").into());}
                let at=start.parse::<isize>()?;
                let n=len.parse::<usize>()?;
                let span=usize::try_from(at).ok().and_then(|a| {
                    let b=a.checked_add(n)?;
                    Some([*byte_to_char.get(&a)?,*byte_to_char.get(&b)?])
                });
                g.nodes.push(Node{span,status:stat.parse()?,word_cost:wcost.parse()?,
                    pos:pos.parse()?,left:left.parse()?,right:right.parse()?,dictionary:dict.parse()?,
                    surface:unhex(surface)?,feature:unhex(feat)?});
            }
            ["E",a,b,c] => g.edges.push((a.parse()?,b.parse()?,c.parse()?)),
            ["B",a] => g.best.push(a.parse()?),
            _=>return Err(invalid("unexpected graph row").into()),
        }
    }
    let n=g.nodes.len();
    if n<2 || g.best.len()<2 || g.best.len()>n
        || g.best.iter().any(|&i|i>=n) || g.edges.iter().any(|&(a,b,_)|a>=n||b>=n) {
        return Err(invalid("bad graph bounds").into());
    }
    Ok(g)
}

fn project_with_protection(g:&Graph,spans:&[[usize;2]],protected_dictionaries:&HashSet<u8>)
        ->(Projection,HashSet<[usize;2]>) {
    let wanted:HashSet<_>=spans.iter().copied().collect();
    let mut protected_spans=HashSet::new();
    let mut before=HashMap::new();
    let mut after=HashMap::new();
    for pair in g.best.windows(3) {
        let n=&g.nodes[pair[1]];
        if n.status<=1 && let Some([a,b])=n.span {
            before.insert(a,pair[0]);
            after.insert(b,pair[2]);
        }
    }
    let mut edge_cost=HashMap::new();
    for &(a,b,c) in &g.edges {edge_cost.entry((a,b)).or_insert(i64::from(c));}
    let mut candidates=Vec::new();
    for (id,n) in g.nodes.iter().enumerate() {
        let Some(span@[a,b])=n.span else {continue;};
        if n.status>1 || !wanted.contains(&span){continue;}
        let (Some(&prev),Some(&next))=(before.get(&a),after.get(&b)) else {continue;};
        let (Some(&l),Some(&r))=(edge_cost.get(&(prev,id)),edge_cost.get(&(id,next))) else {continue;};
        // A reachable exact-span node can veto even if it has no usable reading.
        if protected_dictionaries.contains(&n.dictionary) {protected_spans.insert(span);}
        // MeCab's raw feature omits the surface column; official pronunciation is column 9 including it.
        let Some(pron)=n.feature.split(',').nth(8) else {continue;};
        let right=r-i64::from(g.nodes[next].word_cost);
        candidates.push(Candidate{node_id:id,char_span:span,surface:n.surface.clone(),
            feature:format!("{},{}",n.surface,n.feature),pronunciation:pron.to_owned(),
            pos_id:n.pos,left_id:n.left,right_id:n.right,word_cost:n.word_cost,dictionary_index:n.dictionary,
            is_unknown:n.status==1,is_ignored:n.feature.contains("記号,空白"),
            left_boundary_cost:l,right_boundary_cost:right,right_link_cost:r,boundary_cost:l+right});
    }
    let public:HashSet<_>=candidates.iter().map(|c|c.node_id).collect();
    let connections=g.edges.iter().copied().filter(|&(a,b,_)|public.contains(&a)&&public.contains(&b)).collect();
    (Projection{normalized_text:g.text.clone(),candidates,connections},protected_spans)
}

fn project(g:&Graph,spans:&[[usize;2]])->Projection {
    project_with_protection(g,spans,&HashSet::new()).0
}

fn dictionary_list_path(path:&Path)->Result<&str> {
    let path=path.to_str().ok_or_else(||invalid("dictionary path is not UTF-8"))?;
    if path.contains(['\0',',','"','\r','\n']) {
        return Err(invalid("dictionary path is ambiguous in a MeCab -u list").into());
    }
    Ok(path)
}

/// Read the verified relative-path sequence without sorting or walking the dictionary tree.
pub(crate) fn read_bundled_manifest(manifest:&Path)->Result<String> {
    let manifest=std::path::absolute(manifest)?;
    let root=manifest.parent().ok_or_else(||invalid("bundled manifest has no parent directory"))?;
    let content=std::fs::read_to_string(&manifest)?;
    let content=content.strip_prefix('\u{feff}').unwrap_or(&content);
    let entries:Vec<_>=content.lines().collect();
    if entries.len()!=38 {return Err(invalid("bundled manifest must contain exactly 38 dictionary paths").into());}
    let mut seen=HashSet::new();
    let mut paths=Vec::with_capacity(entries.len());
    for entry in entries {
        let relative=Path::new(entry);
        if entry.contains(['\0','\r',',','"',':'])
            || entry.split(['/', '\\']).any(|part|matches!(part,""|"."|".."))
            || (!cfg!(windows) && entry.contains('\\'))
            || !relative.components().all(|c|matches!(c,std::path::Component::Normal(_)))
            || relative.extension()!=Some(std::ffi::OsStr::new("dic")) {
            return Err(invalid(&format!("invalid bundled dictionary entry: {entry:?}")).into());
        }
        let path=root.join(relative).canonicalize()?;
        if !path.is_file() || !seen.insert(path.clone()) {
            return Err(invalid(&format!("missing or duplicate bundled dictionary file: {entry:?}")).into());
        }
        paths.push(dictionary_list_path(&path)?.to_owned());
    }
    Ok(paths.join(","))
}

fn dictionary_command(exe:&Path,dictionary:&Path,mode:&str,users:Option<&str>)->Command {
    let mut cmd=Command::new(exe);
    cmd.arg(dictionary).arg(mode);
    if let Some(users)=users {cmd.arg("-u").arg(users);}
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    cmd
}

pub(crate) fn check_dictionaries(exe:&Path,dictionary:&Path,users:Option<&str>)->Result<()> {
    let out=dictionary_command(exe,dictionary,"--check-dictionaries",users).stdin(Stdio::null()).output()?;
    if !out.status.success() {
        return Err(invalid(&format!("MeCab startup check failed: {}: {}",out.status,String::from_utf8_lossy(&out.stderr).trim_end())).into());
    }
    Ok(())
}

mod worker;

pub(crate) struct RegisteredDictionaries {
    worker: std::cell::RefCell<Option<worker::Worker>>,
    users:Option<String>,
    protected_dictionaries:HashSet<u8>,
}

impl RegisteredDictionaries {
    fn request(&self, mode: u8, input: &[u8]) -> Option<Vec<u8>> {
        let mut worker = self.worker.borrow_mut();
        match worker.as_mut()?.call(mode, input) {
            Ok(output) => Some(output),
            Err(_) => {
                *worker = None;
                None
            }
        }
    }

    pub(crate) fn acoustic_rows(&self, exe: &Path, features: &[String]) -> Result<Vec<NjdAcousticPos>> {
        let shared = self.uses_shared_acoustic_rules();
        let bytes = njd_input(features)?;
        let mode = if shared { 4 } else { 2 };
        if let Some(output) = self.request(mode, &bytes) {
            return parse_njd_acoustic_pos(&output);
        }
        njd_acoustic_pos_for_dictionary(exe, features, shared)
    }

    pub(crate) fn acoustic_labels(&self, exe: &Path, features: &[String]) -> Result<Vec<String>> {
        let shared = self.uses_shared_acoustic_rules();
        let bytes = njd_input(features)?;
        let mode = if shared { 5 } else { 3 };
        if let Some(output) = self.request(mode, &bytes) {
            return Ok(std::str::from_utf8(&output)?.lines().map(str::to_owned).collect());
        }
        acoustic_labels_for_dictionary(exe, features, shared)
    }

    pub(crate) fn uses_shared_acoustic_rules(&self) -> bool {
        self.protected_dictionaries.is_empty()
    }

    pub(crate) fn open(exe:&Path,dictionary:&Path,manifest:Option<&Path>,
                       personal:Option<&Path>)->Result<Self> {
        let mut users=manifest.map(read_bundled_manifest).transpose()?;
        let personal_position=if let Some(path)=personal {
            dictionary_list_path(path)?;
            if path.extension()!=Some(std::ffi::OsStr::new("dic")) {
                return Err(invalid("personal dictionary must be a compiled .dic file").into());
            }
            let path=path.canonicalize()?;
            if !path.is_file() {
                return Err(invalid("personal dictionary is not a file").into());
            }
            let path=dictionary_list_path(&path)?;
            let list=users.get_or_insert_with(String::new);
            if list.split(',').any(|shared|shared==path) {
                return Err(invalid("personal dictionary is already in the shared list").into());
            }
            if !list.is_empty() {list.push(',');}
            list.push_str(path);
            Some(list.split(',').count())
        } else {None};
        check_dictionaries(exe,dictionary,users.as_deref())?;
        // System is ID 0; user IDs are one-based positions in the checked list.
        let protected_dictionaries=personal_position.map(u8::try_from).transpose()?.into_iter().collect();
        let worker = if std::env::var("AIVIS_RS_ACOUSTIC_WORKER").as_deref() != Ok("0") {
            worker::Worker::start(exe, dictionary, users.as_deref()).ok()
        } else { None };
        Ok(Self { worker: std::cell::RefCell::new(worker), users, protected_dictionaries })
    }
}

fn read_graph(exe:&Path,dictionary:&Path,users:Option<&str>,text:&str)->Result<Graph> {
    if text.len()>4096 || text.contains('\0') {return Err(invalid("invalid text length or NUL").into());}
    let mut cmd=dictionary_command(exe,dictionary,"--graph",users);
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut proc=cmd.spawn()?;
    let mut stdin=proc.stdin.take().ok_or_else(||invalid("no graph stdin"))?;
    let send=stdin.write_all(text.as_bytes());
    drop(stdin);
    let out=proc.wait_with_output()?;
    send?;
    if !out.status.success(){return Err(invalid(&format!("OpenJTalk graph helper failed: {}",out.status)).into());}
    parse(&out.stdout)
}

// The verification path supports unquoted, UTF-8 manager rows, not general CSV.
// Mirror the limits and grammar at the native boundary for direct helper calls.
const MAX_PERSONAL_CSV:usize=1024*1024;
const MAX_PERSONAL_LINE:usize=4096;

fn csv_decimal(s:&str,max:u32)->Option<u32> {
    if s.is_empty() || !s.bytes().all(|b|b.is_ascii_digit()) {return None;}
    let value=s.parse::<u32>().ok()?;
    (value<=max).then_some(value)
}

fn validate_personal_csv(bytes:&[u8])->Result<usize> {
    let text=std::str::from_utf8(bytes)?;
    if bytes.len()>MAX_PERSONAL_CSV || text.starts_with('\u{feff}') {
        return Err(invalid("oversized personal CSV or unexpected BOM").into());
    }
    let mut rows=0;
    for row in text.lines() {
        let bad=||invalid(&format!("malformed personal CSV row {}",rows+1));
        if row.len()>MAX_PERSONAL_LINE || row.bytes().any(|b|b.is_ascii_control() || b==b'"') {return Err(bad().into());}
        let mut fields=["";15];
        let mut columns=row.split(',');
        for field in &mut fields {
            *field=columns.next().ok_or_else(&bad)?;
            if field.trim_matches(' ').is_empty() {return Err(bad().into());}
        }
        if columns.next().is_some() || csv_decimal(fields[1],65535).is_none()
            || csv_decimal(fields[1],65535)!=csv_decimal(fields[2],65535) {
            return Err(bad().into());
        }
        let (cost,limit)=fields[3].strip_prefix('-').map_or((fields[3],32767),|s|(s,32768));
        if csv_decimal(cost,limit).is_none() {return Err(bad().into());}
        // Compound features stay in their CSV columns; accent/mora has one pair per component.
        let components=fields[13].split(':').count();
        if fields[10..=12].iter().any(|field| field.split(':').count()!=components
            || field.split(':').any(|part|part.trim_matches(' ').is_empty())) {return Err(bad().into());}
        for pair in fields[13].split(':') {
            let (accent,mora)=pair.split_once('/').ok_or_else(&bad)?;
            let accent=csv_decimal(accent,32767).ok_or_else(&bad)?;
            let mora=csv_decimal(mora,32767).ok_or_else(&bad)?;
            if mora==0 || accent>mora {return Err(bad().into());}
        }
        rows+=1;
    }
    if rows==0 {return Err(invalid("empty personal CSV").into());}
    Ok(rows)
}

fn plain_metadata(path:&Path)->Result<fs::Metadata> {
    let meta=fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {return Err(invalid("symlink in compiler path").into());}
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes()&0x400!=0 {return Err(invalid("reparse point in compiler path").into());}
    }
    Ok(meta)
}

// Callers must keep the ancestor namespace stable for this local operation.
// These checks reject redirects, but are not a sandbox against concurrent renames.
fn plain_parents(path:&Path)->Result<()> {
    let parents:Vec<_>=path.ancestors().skip(1).collect();
    for parent in parents.into_iter().rev() {
        if !plain_metadata(parent)?.is_dir() {return Err(invalid("compiler path parent is not a directory").into());}
    }
    Ok(())
}

struct CompileStage(PathBuf);

impl CompileStage {
    fn create(parent:&Path)->Result<Self> {
        static NEXT:AtomicU64=AtomicU64::new(0);
        let sequence=NEXT.fetch_add(1,Ordering::Relaxed);
        Self::create_at(parent.join(format!("personal-{}-{sequence}",std::process::id())))
    }

    fn create_at(path:PathBuf)->Result<Self> {
        let mut builder=fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path)?; // On Windows inherit the app-owned parent's private ACL.
        Ok(Self(path))
    }
}

impl Drop for CompileStage {
    fn drop(&mut self) {
        // Best effort on OS errors; only a successfully created stage is owned.
        let _=fs::remove_dir_all(&self.0);
    }
}

/// Owns the temporary files. Borrowed registration is valid only while this is held.
pub(crate) struct StagedPersonalDictionary {
    registered:RegisteredDictionaries,
    _stage:CompileStage,
    personal:PathBuf,
}

impl StagedPersonalDictionary {
    pub(crate) fn path(&self)->&Path {&self.personal}
    pub(crate) fn registration(&self)->&RegisteredDictionaries {&self.registered}
}

/// Compile and preflight a snapshot without publishing it. `staging_parent` must
/// already be private to the app; the trusted helper and system paths must be absolute.
/// Input is an owned/app-serialized CSV buffer, not an arbitrary file or path.
pub(crate) fn compile_personal_dictionary(exe:&Path,dictionary:&Path,manifest:Option<&Path>,
        csv:&[u8],staging_parent:&Path)->Result<StagedPersonalDictionary> {
    if !exe.is_absolute() || !dictionary.is_absolute() {
        return Err(invalid("compiler helper and system directory must be absolute").into());
    }
    let parent=std::path::absolute(staging_parent)?;
    plain_parents(&parent)?;
    if !plain_metadata(&parent)?.is_dir() {return Err(invalid("staging parent is not a directory").into());}
    let rows=validate_personal_csv(csv)?;
    let stage=CompileStage::create(&parent)?;
    {
        let mut input=fs::OpenOptions::new().write(true).create_new(true)
            .open(stage.0.join("input.csv"))?;
        input.write_all(csv)?;
    }
    let out=dictionary_command(exe,dictionary,"--compile-user-dic",None)
        .current_dir(&stage.0).stdin(Stdio::null()).output()?;
    if !out.status.success() {
        return Err(invalid(&format!(
            "MeCab user dictionary compilation failed: {}: {}",out.status,
            String::from_utf8_lossy(&out.stderr).trim_end())).into());
    }
    let last=std::str::from_utf8(&out.stdout)?.lines().last();
    let report=format!("USER_DIC_ENTRIES\t{rows}");
    if last!=Some(report.as_str()) {
        return Err(invalid("loaded personal entry count does not match the CSV").into());
    }
    let compiled=stage.0.join("compiled");
    if !plain_metadata(&compiled)?.is_dir() {return Err(invalid("missing compiled directory").into());}
    let personal=compiled.join("personal.dic");
    let result=plain_metadata(&personal)?;
    if !result.is_file() || result.len()==0 {
        return Err(invalid("compiled personal dictionary is not a nonempty regular file").into());
    }
    let registered=RegisteredDictionaries::open(exe,dictionary,manifest,Some(&personal))?;
    // Probe graph transport with bounded input, not whether a personal node wins.
    read_graph(exe,dictionary,registered.users.as_deref(),"これは辞書の試験です")?;
    Ok(StagedPersonalDictionary{_stage:stage,personal,registered})
}

/// Diagnostic baseline only: the pinned candidate graph's unselected feature list.
pub fn baseline(exe:&Path,dictionary:&Path,text:&str)->Result<(String,Vec<String>)> {
    let graph=read_graph(exe,dictionary,None,text)?;
    let features=graph.default_features();
    Ok((graph.text,features))
}
pub fn candidates(exe:&Path,dictionary:&Path,text:&str,front:&super::frontend::Frontend)->Result<Projection> {
    let graph=read_graph(exe,dictionary,None,text)?;
    let spans=front.surface_spans(&graph.text);
    Ok(project(&graph,&spans))
}


#[derive(Serialize)]
pub struct Selection {
    pub normalized_text: String,
    pub selected_features: Vec<String>,
    pub model_targets: usize,
    pub replacements: usize,
}

struct Resolved<'a> {
    span:[usize;2], range:std::ops::Range<usize>, surface:&'a str, paths:Vec<&'a Candidate>,
}

fn select_segment(graph:&Graph, front:&super::frontend::Frontend,
                  native:&mut super::NativeTsqyomi, spans:&[[usize;2]],
                  protected_dictionaries:&HashSet<u8>)->Result<Selection> {
    use super::frontend::{canonical,Target};
    use super::joint::{self,PathChoice};
    let mut features=graph.default_features();
    let mut out=Selection{normalized_text:graph.text.clone(),selected_features:Vec::new(),model_targets:0,replacements:0};
    if spans.is_empty(){out.selected_features=features;return Ok(out);}
    let (projection,protected_spans)=project_with_protection(graph,spans,protected_dictionaries);
    let base:Vec<_>=graph.best.iter().map(|&i|&graph.nodes[i]).filter(|n|n.status<=1).collect();
    let mut feature_i=0;
    let mapping:Vec<_>=base.iter().map(|n|if n.feature.starts_with("記号,空白,"){None}else{
        let i=feature_i;feature_i+=1;Some(i)
    }).collect();
    let col=|n:&Node,i:usize| n.feature.split(',').nth(i).map(str::to_owned).unwrap_or_default();
    let numeral=|n:&Node|n.feature.starts_with("名詞,数,");
    let mut resolved=Vec::new();
    let mut targets=Vec::new();
    for &span@[a,b] in spans {
        let Some(start)=base.iter().position(|n|n.span.is_some_and(|x|x[0]==a)) else {continue;};
        let mut cursor=a;
        let mut end=None;
        for (j,n) in base.iter().enumerate().skip(start) {
            let Some([lo,hi])=n.span else {break;};
            if lo!=cursor || hi>b || hi<=lo {break;}
            cursor=hi;
            if hi==b {end=Some(j+1);break;}
        }
        let Some(end)=end else {continue;};
        // Veto replacements, but keep the raw best path (never promote a loser).
        if protected_spans.contains(&span)
            || base[start..end].iter().any(|n|protected_dictionaries.contains(&n.dictionary)) {continue;}

        // A contiguous dictionary-owned question-number plus minute counter
        // belongs to the clock reading, not the competing lexical reading.
        if base[start..end].windows(2).any(|pair|
            pair[0].surface=="何" && pair[1].surface=="分" &&
            pair[1].feature.starts_with("名詞,接尾,助数詞,") &&
            pair[0].span.zip(pair[1].span).is_some_and(|(a,b)|a[1]==b[0])
        ) {continue;}
        let prev=start.checked_sub(1).map(|j|base[j]);
        let next=base.get(end).copied();
        if (numeral(base[start]) && prev.is_some_and(|n|numeral(n)&&n.span.is_some_and(|s|s[1]==a)))
          || (numeral(base[end-1]) && next.is_some_and(|n|numeral(n)&&n.span.is_some_and(|s|s[0]==b))) {continue;}
        let mut paths:Vec<_>=projection.candidates.iter().filter(|p|p.char_span==span && !p.is_ignored).collect();
        let Some(surface)=paths.first().map(|p|p.surface.as_str()) else {continue;};
        paths.retain(|p|p.surface==surface && front.reading_class(surface,&p.pronunciation).is_some());
        if end-start==1 && col(base[start],0)=="動詞" && col(base[start],4)=="一段" {
            if let Some(n)=next.filter(|n|n.span.is_some_and(|s|s[0]==b)) {
                let negative=col(base[start],5)=="未然形" && col(n,0)=="助動詞" && col(n,4)=="特殊・ヌ";
                let past=col(base[start],5).starts_with("連用") && (
                    (matches!(n.surface.as_str(),"て"|"で") && n.feature.starts_with("助詞,接続助詞,"))
                    || col(n,4)=="特殊・タ");
                if negative||past {
                    paths.retain(|p|{
                        let fs:Vec<_>=p.feature.split(',').collect();
                        let conjugation=fs.get(5).copied().unwrap_or("");
                        let format=if negative {"未然形"} else if conjugation.starts_with("五段") && conjugation!="五段・サ行" {"連用タ接続"} else {"連用形"};
                        fs.get(1)==Some(&"動詞") && fs.get(6)==Some(&format)
                    });
                }
            }
        }
        let mut ids=HashSet::new();
        let readings=paths.iter().filter_map(|p|{
            let class=front.reading_class(surface,&p.pronunciation)?;
            ids.insert(class).then(||canonical(&p.pronunciation))
        }).collect::<Vec<_>>();
        if readings.len()<2 {continue;}
        targets.push(Target{char_span:span,surface:surface.into(),pronunciations:readings});
        resolved.push(Resolved{span,range:start..end,surface,paths});
    }
    if !targets.is_empty() {
        let predictions=front.predict(native,&graph.text,&targets)?;
        out.model_targets=predictions.len();
        let mut applicable=Vec::new();
        for (mut t,pred) in resolved.into_iter().zip(predictions) {
            let default=base[t.range.clone()].iter().map(|n|col(n,8)).collect::<String>();
            let default_class=front.reading_class(t.surface,&default);

            let old=&base[t.range.clone()];
            let prev=t.range.start.checked_sub(1).map(|j|base[j]).filter(|n|n.span.is_some_and(|s|s[1]==t.span[0]));
            let next=base.get(t.range.end).copied().filter(|n|n.span.is_some_and(|s|s[0]==t.span[1]));
            let prev2=t.range.start.checked_sub(2).map(|j|base[j])
                .filter(|n|n.span.zip(prev.and_then(|p|p.span)).is_some_and(|(a,b)|a[1]==b[0]));
            let fragment=prev.is_some_and(|n|n.feature.starts_with("名詞,一般,")
                && n.surface.chars().all(|c|('ぁ'..='ゖ').contains(&c)))
                && prev2.is_some_and(|n|n.feature.starts_with("動詞,"));
            let compound=old.len()==1 && old[0].feature.starts_with("名詞,接尾,")
                && prev.is_some_and(|n|n.feature.starts_with("名詞,")&&!n.feature.starts_with("名詞,副詞可能,"))
                && !fragment && !t.paths.iter().any(|x|x.pronunciation==default);
            let preserve_adjective=t.surface=="十分" && old.len()==1
                && old[0].feature.starts_with("名詞,形容動詞語幹,")
                && next.is_some_and(|n|matches!(n.surface.as_str(),"に"|"な"));
            let preserve_time=t.surface=="時" && (prev.is_some_and(|n|n.feature.starts_with("助詞,連体化,"))
                || next.is_some_and(|n|n.surface=="あたかも"));
            if !default.is_empty() && (compound||preserve_adjective||preserve_time||front.preserve(t.surface,&default)) {continue;}
            let mut chosen=pred.class_id;
            let force_adverb=t.surface=="後" && next.is_some_and(|n|n.surface=="を"&&n.feature.starts_with("助詞,格助詞,"))
                && !prev.is_some_and(|n|n.feature.starts_with("名詞,"));
            let force_inning=t.surface=="表" && prev.is_some_and(|n|n.surface=="回"&&n.feature.starts_with("名詞,接尾,助数詞,"))
                && prev2.is_some_and(numeral);
            if force_adverb||force_inning {
                let allowed:HashSet<_>=t.paths.iter()
                    .filter(|p|(force_adverb && p.feature.split(',').skip(1).take(2).eq(["名詞","副詞可能"]))
                        || (force_inning && canonical(&p.pronunciation)=="オモテ"))
                    .map(|p|p.pronunciation.as_str()).collect();
                if allowed.len()==1 {
                    if let Some(class)=front.reading_class(t.surface,allowed.into_iter().next().unwrap()){chosen=class;}
                }
            }
            if Some(chosen)==default_class {continue;}
            t.paths.retain(|p|front.reading_class(t.surface,&p.pronunciation)==Some(chosen));
            if !t.paths.is_empty(){applicable.push(t);}
        }
        let edges=projection.connections.iter().map(|&(a,b,c)|((a,b),i64::from(c))).collect();
        let mut ranges=Vec::new();
        let mut start=0;
        while start<applicable.len() {
            let mut end=start+1;
            while end<applicable.len() && applicable[end-1].span[1]==applicable[end].span[0]
                    && applicable[end-1].range.end==applicable[end].range.start {end+=1;}
            let group=&applicable[start..end];
            let options:Vec<Vec<PathChoice>>=group.iter().map(|t|t.paths.iter().map(|&p|PathChoice{
                path_id:p.node_id,node_ids:vec![p.node_id],
                left_boundary_cost:p.left_boundary_cost,right_boundary_cost:p.right_boundary_cost,boundary_cost:p.boundary_cost
            }).collect()).collect();
            for (target,selected) in group.iter().zip(joint::select(&options,&edges)) {
                let mut mapped=mapping[target.range.clone()].iter().filter_map(|&x|x);
                if let Some(start_f)=mapped.next(){
                    let end_f=mapped.last().unwrap_or(start_f)+1;
                    if let Some(path)=target.paths.iter().find(|p|p.node_id==selected){
                        ranges.push((start_f..end_f,path.feature.clone()));
                    }
                }
            }
            start=end;
        }
        out.replacements=ranges.len();
        for (range,feature) in ranges.into_iter().rev(){features.splice(range,[feature]);}
    }
    out.selected_features=features;
    Ok(out)
}

/// Verification entry point; no HTTP, no Python and no golden inputs in the runtime.
pub fn select_features(exe:&Path,dictionary:&Path,text:&str,front:&super::frontend::Frontend,
                       native:&mut super::NativeTsqyomi)->Result<Selection> {
    select_features_with_user_dictionaries(exe,dictionary,None,text,front,native)
}

pub(crate) fn select_features_with_user_dictionaries(exe:&Path,dictionary:&Path,users:Option<&str>,
        text:&str,front:&super::frontend::Frontend,native:&mut super::NativeTsqyomi)->Result<Selection> {
    select_features_impl(&|part| read_graph(exe,dictionary,users,part),&HashSet::new(),text,front,native)
}

pub(crate) fn select_features_with_registered_dictionaries(exe:&Path,dictionary:&Path,
        registered:&RegisteredDictionaries,text:&str,front:&super::frontend::Frontend,
        native:&mut super::NativeTsqyomi)->Result<Selection> {
    let graph = |part: &str| {
        if part.len() <= 4096 && !part.contains('\0')
            && let Some(output) = registered.request(1, part.as_bytes())
        {
            return parse(&output);
        }
        read_graph(exe, dictionary, registered.users.as_deref(), part)
    };
    select_features_impl(&graph,&registered.protected_dictionaries,text,front,native)
}

fn select_features_impl(read: &impl Fn(&str) -> Result<Graph>, protected_dictionaries:&HashSet<u8>,
        text:&str,front:&super::frontend::Frontend,native:&mut super::NativeTsqyomi)->Result<Selection> {
    let graph=read(text)?;
    let spans=front.surface_spans(&graph.text);
    let segments=super::surface::processing_segments(&graph.text,&spans);
    if segments.len()<=1 {return select_segment(&graph,front,native,&spans,protected_dictionaries);}
    let chars:Vec<char>=graph.text.chars().collect();
    let mut out=Selection{normalized_text:graph.text,selected_features:Vec::new(),model_targets:0,replacements:0};
    for [a,b] in segments {
        let part: String=chars[a..b].iter().collect();
        let part_graph=read(&part)?;
        let row=select_segment(&part_graph,front,native,&front.surface_spans(&part_graph.text),
            protected_dictionaries)?;
        out.model_targets+=row.model_targets;
        out.replacements+=row.replacements;
        out.selected_features.extend(row.selected_features);
    }
    Ok(out)
}



#[derive(Serialize)]
pub struct NjdDiagnostic {
    pub string:String, pub read:String, pub pron:String, acc:i32, mora_size:i32, chain_flag:i32,
}

fn njd_helper(exe:&Path, features:&[String], mode:&str)->Result<Vec<u8>> {
    let bytes = njd_input(features)?;
    run_njd(exe, mode, bytes)
}

fn njd_input(features: &[String]) -> Result<Vec<u8>> {
    let mut bytes=Vec::new();
    for row in features {
        if row.is_empty() || row.contains(['\0','\r','\n']) {return Err(invalid("invalid NJD feature row").into());}
        bytes.extend_from_slice(row.as_bytes());
        bytes.push(b'\n');
    }
    if bytes.len()>=65536 || features.len()>4096 {return Err(invalid("oversized NJD diagnostic input").into());}
    Ok(bytes)
}

fn run_njd(exe: &Path, mode: &str, bytes: Vec<u8>) -> Result<Vec<u8>> {
    if bytes.is_empty(){return Ok(Vec::new());}
    let mut cmd=Command::new(exe);
    cmd.arg(mode).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut proc=cmd.spawn()?;
    let mut stdin=proc.stdin.take().ok_or_else(||invalid("no NJD stdin"))?;
    let sent=stdin.write_all(&bytes);
    drop(stdin);
    let out=proc.wait_with_output()?;
    sent?;
    if !out.status.success(){return Err(invalid(&format!("NJD diagnostic failed: {}",out.status)).into());}
    Ok(out.stdout)
}

pub fn acoustic_labels(exe:&Path,features:&[String])->Result<Vec<String>> {
    acoustic_labels_for_dictionary(exe, features, false)
}

pub(crate) fn acoustic_labels_for_dictionary(exe:&Path,features:&[String],shared:bool)->Result<Vec<String>> {
    let mode = if shared { "--njd-shared-acoustic-labels" } else { "--njd-acoustic-labels" };
    let output=njd_helper(exe,features,mode)?;
    Ok(std::str::from_utf8(&output)?.lines().map(str::to_owned).collect())
}

#[derive(Serialize)]
pub struct NjdAcousticPos {
    pub surface:String, pub read:String, pub pron:String,
    pub acc:i32, pub mora_size:i32, pub chain_flag:i32,
    pub pos:String, pub pos_group1:String, pub pos_group2:String, pub pos_group3:String,
}

fn parse_njd_acoustic_pos(output:&[u8])->Result<Vec<NjdAcousticPos>> {
    if output.len()>=65536 {
        return Err(invalid("oversized NJD acoustic POS response").into());
    }
    let mut rows=Vec::new();
    for line in std::str::from_utf8(output)?.lines() {
        if rows.len()>=4096 {
            return Err(invalid("too many NJD acoustic POS rows").into());
        }
        let mut fields=line.split('\t');
        let mut next=|| fields.next().ok_or_else(||invalid("short NJD acoustic POS row"));
        let text=|field:&str|->Result<String> {
            if field.len()%2!=0 || !field.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(invalid("invalid NJD acoustic POS hex field").into());
            }
            let mut bytes=Vec::with_capacity(field.len()/2);
            for pair in field.as_bytes().chunks_exact(2) {
                let digits=std::str::from_utf8(pair)?;
                bytes.push(u8::from_str_radix(digits,16)?);
            }
            Ok(String::from_utf8(bytes)?)
        };
        let surface=text(next()?)?;
        let read=text(next()?)?;
        let pron=text(next()?)?;
        let acc=next()?.parse()?;
        let mora_size=next()?.parse()?;
        let chain_flag=next()?.parse()?;
        if mora_size<0 {
            return Err(invalid("negative NJD acoustic POS mora size").into());
        }
        let row=NjdAcousticPos {
            surface,read,pron,acc,mora_size,chain_flag,
            pos:text(next()?)?,
            pos_group1:text(next()?)?,
            pos_group2:text(next()?)?,
            pos_group3:text(next()?)?,
        };
        if fields.next().is_some() {
            return Err(invalid("long NJD acoustic POS row").into());
        }
        rows.push(row);
    }
    Ok(rows)
}

pub fn njd_acoustic_pos(exe:&Path,features:&[String])->Result<Vec<NjdAcousticPos>> {
    njd_acoustic_pos_for_dictionary(exe, features, false)
}

pub(crate) fn njd_acoustic_pos_for_dictionary(exe:&Path,features:&[String],shared:bool)->Result<Vec<NjdAcousticPos>> {
    let mode = if shared { "--njd-shared-acoustic-pos" } else { "--njd-acoustic-pos" };
    let output=njd_helper(exe,features,mode)?;
    parse_njd_acoustic_pos(&output)
}

pub fn njd_accent_subset(exe:&Path,features:&[String])->Result<Vec<NjdDiagnostic>> {
    let output=njd_helper(exe,features,"--njd-accent-subset")?;
    std::str::from_utf8(&output)?.lines().map(|line|{
        let fields:Vec<_>=line.split('\t').collect();
        let [string,read,pron,acc,mora_size,chain_flag]=fields.as_slice() else {
            return Err(invalid("invalid NJD diagnostic row").into());
        };
        Ok(NjdDiagnostic{string:unhex(string)?,read:unhex(read)?,pron:unhex(pron)?,
            acc:acc.parse()?,mora_size:mora_size.parse()?,chain_flag:chain_flag.parse()?})
    }).collect()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acoustic_pos_wire_rows() {
        let line="e78cab\te3838d\te382b3\t1\t2\t-1\t50\t31\t32\t33";
        let rows=parse_njd_acoustic_pos(format!("{line}\r\n").as_bytes()).unwrap();
        assert_eq!(rows.len(),1);
        let r=&rows[0];
        assert_eq!((r.surface.as_str(),r.read.as_str(),r.pron.as_str()),("猫","ネ","コ"));
        assert_eq!((r.acc,r.mora_size,r.chain_flag),(1,2,-1));
        assert_eq!((r.pos.as_str(),r.pos_group1.as_str(),r.pos_group2.as_str(),
                    r.pos_group3.as_str()),("P","1","2","3"));

        for bad in [format!("{line}\t"), line.rsplit_once('\t').unwrap().0.to_owned(),
                    line.replace("e78cab","xz"), line.replace("e78cab","ff"),
                    line.replace("\t2\t","\t-2\t")] {
            assert!(parse_njd_acoustic_pos(bad.as_bytes()).is_err());
        }
        assert!(parse_njd_acoustic_pos(format!("{line}\n").repeat(4097).as_bytes()).is_err());
        assert!(parse_njd_acoustic_pos("0".repeat(65536).as_bytes()).is_err());
    }

    // Independent local checks, not executed here:
    // - Rebuild/link the helper against the pinned public mecab_dict_index.
    // - Compile real synthetic winning and reachable-losing CSVs using Unicode
    //   and space source/staging paths (including CRLF). Verify absolute Unicode
    //   .dic reopening through the existing registration path, not just wmain.
    // - Compare one-/two-segment G/E/B graphs and protection with pinned Python
    //   at IDs 1 and 39, and rerun the existing 42-test baseline.
    // - Exercise missing/empty/malformed/mixed CSV, extra switches, file/dir/link
    //   collisions, repeated calls and failed preflight. Verify cleanup, unchanged
    //   source/sentinel bytes, and that the previously registered sentinel still loads.

    #[test]
    fn personal_csv_validates_all_rows() {
        const SINGLE:&str="試験,1348,1348,-1000,名詞,一般,*,*,*,*,試験,シケン,シケン,1/3,*";
        const COMPOUND:&str="試験語,1348,1348,1000,名詞,一般,*,*,*,*,試験:語,シケン:ゴ,シケン:ゴ,1/3:0/1,*";
        assert_eq!(validate_personal_csv(SINGLE.as_bytes()).unwrap(),1);
        assert_eq!(validate_personal_csv(format!("{SINGLE}\r\n{COMPOUND}\r\n").as_bytes()).unwrap(),2);
        for bad in [
            String::new()," \r\n".into(),format!("{SINGLE}\nnot a row\n"),
            format!("{SINGLE}\r"),format!("{SINGLE}\n\n"),format!("{SINGLE},extra"),
            SINGLE.replace("1348,-1000","oops,-1000"),COMPOUND.replace("1/3:0/1","1/3::0/1"),
            SINGLE.replace("試験","\0"),SINGLE.replace("試験",&"x".repeat(MAX_PERSONAL_LINE)),
        ] {
            assert!(validate_personal_csv(bad.as_bytes()).is_err());
        }
        assert!(validate_personal_csv(b"\xff").is_err());
        assert!(validate_personal_csv(&vec![b'x';MAX_PERSONAL_CSV+1]).is_err());
    }

    #[test]
    fn private_compile_stage_never_reuses_existing_paths() {
        let parent=CompileStage::create(&std::env::temp_dir()).unwrap();
        let sentinel=parent.0.join("sentinel.dic");
        fs::write(&sentinel,b"sentinel").unwrap();
        assert!(CompileStage::create_at(sentinel.clone()).is_err());
        let first=CompileStage::create(&parent.0).unwrap();
        let second=CompileStage::create(&parent.0).unwrap();
        assert_ne!(first.0,second.0);
        assert!(CompileStage::create_at(first.0.clone()).is_err());
        let first_path=first.0.clone();
        drop(first);
        assert!(!first_path.exists());
        assert!(second.0.is_dir());
        assert_eq!(fs::read(sentinel).unwrap().as_slice(),b"sentinel");
    }

    // Traverse E edges independently of the B path used to identify winners.
    fn reachable(graph:&Graph,start:usize,reverse:bool)->HashSet<usize> {
        let mut links=vec![Vec::new();graph.nodes.len()];
        for &(a,b,_) in &graph.edges {
            let (from,to)=if reverse {(b,a)}else{(a,b)};
            links[from].push(to);
        }
        let mut seen=HashSet::new();
        let mut pending=vec![start];
        while let Some(id)=pending.pop() {
            if seen.insert(id) {pending.extend(links[id].iter().copied());}
        }
        seen
    }

    // Verification plan (not run):
    // - Use the pinned helper/system dictionary, ordered manifest, frontend/ONNX
    //   assets and existing oracles. Cover both <=1 and >1 processing segments;
    //   verify the latter on normalized text, not by assuming punctuation splits.
    //   Compare no-personal system/shared controls with their pinned references.
    // - With either profile, an explicitly empty, missing, ambiguous, duplicate
    //   (shared), or incompatible .dic must fail at open, before either graph
    //   route. Also check NUL and >4096-byte inputs fail on the initial graph read.
    // - Independently compile compatible personal .dic fixtures with a winning
    //   entry and a losing entry at rewrite-eligible spans. Check the actual G
    //   IDs, B membership and E links to the best-path boundaries on both the
    //   whole-input and segment-local graphs. Compare selections with the same
    //   -u list with and without protection: require an unprotected rewrite in
    //   both cases. With protection, keep the raw personal winner in one case
    //   and the raw non-personal winner in the other (no promotion of the loser).
    // - The existing index-5 counterfactual (raw ORI, unprotected allows FURI,
    //   protected loser keeps ORI rather than choosing KUDARI) is not that fixture.
    // Review limits: read_bundled_manifest, check_dictionaries, read_graph,
    // Pipeline::open and the old selectors keep their supplied signatures.
    // No out-of-scope caller edit is required. Helper acceptance (including
    // personal-only registration), ID order, build and fixture parity are unverified.

    #[test]
    fn nonwinning_projected_candidate_requires_explicit_protection() {
        let span=[0,1];
        let node=|span,status,dictionary|Node{
            span,status,word_cost:0,pos:0,left:0,right:0,dictionary,
            surface:"x".into(),feature:"*,*,*,*,*,*,*,*,X".into(),
        };
        let mut graph=Graph{
            text:"x".into(),
            nodes:vec![node(None,2,0),node(Some(span),0,0),node(Some(span),0,7),node(None,3,0)],
            edges:vec![(0,1,0),(1,3,0),(0,2,10),(2,3,0)],
            best:vec![0,1,3],
        };
        let (projection,protected)=project_with_protection(&graph,&[span],&HashSet::new());
        let paths=&projection.candidates;
        assert!(protected.is_empty());
        assert_eq!(paths.iter().map(|p|p.node_id).collect::<Vec<_>>(),[1,2]);
        assert!(!graph.best.contains(&paths[1].node_id));
        assert!(paths[1].boundary_cost>paths[0].boundary_cost);
        assert!(project_with_protection(&graph,&[span],&HashSet::from([u8::MAX])).1.is_empty());
        let personal=HashSet::from([7]);
        for feature in ["*,*,*,*,*,*,*,*,X","記号,空白,*,*,*,*,*,*,X","*"] {
            graph.nodes[2].feature=feature.into();
            assert_eq!(project_with_protection(&graph,&[span],&personal).1,HashSet::from([span]));
        }
        graph.edges.retain(|&(a,b,_)|(a,b)!=(2,3));
        assert!(project_with_protection(&graph,&[span],&personal).1.is_empty());
    }

    #[test]
    #[ignore="requires the local helper, system dictionary and bundled manifest"]
    fn bundled_koko_graph_probe() {
        let path=|name:&str|std::path::PathBuf::from(std::env::var_os(name).unwrap());
        let exe=path("AIVIS_TSQYOMI_GRAPH_EXE");
        let dic=path("AIVIS_TSQYOMI_GRAPH_DICT");
        let users=read_bundled_manifest(&path("AIVIS_TSQYOMI_BUNDLED_MANIFEST")).unwrap();
        let text="\u{3053}\u{3053}\u{306f}\u{5b66}\u{6821}\u{3067}\u{3059}";
        for (label,users) in [("system",None),("bundled",Some(users.as_str()))] {
            let graph=read_graph(&exe,&dic,users,text).unwrap();
            assert_eq!(graph.text,text);
            let from_bos=reachable(&graph,graph.best[0],false);
            let to_eos=reachable(&graph,*graph.best.last().unwrap(),true);
            for (id,n) in graph.nodes.iter().enumerate().filter(|(_,n)|
                n.surface=="\u{3053}\u{3053}" && n.span==Some([0,2])) {
                eprintln!("{label}\t{id}\traw_feature={:?}\tdictionary_index={}\ton_best_path={}\tfrom_bos={}\tto_eos={}",
                    n.feature,n.dictionary,graph.best.contains(&id),from_bos.contains(&id),to_eos.contains(&id));
            }
        }
    }

    #[test]
    #[ignore="requires the pinned selection reference, dictionary and native ONNX assets"]
    fn selection_oracle_report() {
        let path=|name:&str|std::path::PathBuf::from(std::env::var_os(name).unwrap());
        let model=path("AIVIS_TSQYOMI_V6_MODEL");
        let front=super::super::frontend::Frontend::open(model.parent().unwrap()).unwrap();
        let mut native=super::super::NativeTsqyomi::open(&model,4).unwrap();
        let exe=path("AIVIS_TSQYOMI_GRAPH_EXE");
        let dic=path("AIVIS_TSQYOMI_GRAPH_DICT");
        let fixture:Vec<serde_json::Value>=serde_json::from_slice(
            &std::fs::read(path("AIVIS_TSQYOMI_SELECTION_FIXTURE")).unwrap()).unwrap();
        let mut misses=Vec::new();
        let mut njd_misses=Vec::new();
        for (i,item) in fixture.iter().enumerate() {
            let actual=select_features(&exe,&dic,item["text"].as_str().unwrap(),&front,&mut native).unwrap();
            let njd=njd_accent_subset(&exe,&actual.selected_features).unwrap();
            if serde_json::to_value(njd).unwrap()!=item["njd_before_python_postprocessing"] {njd_misses.push(i);}
            if serde_json::to_value(&actual.selected_features).unwrap()!=item["selected_features"] {
                let expected:Vec<String>=serde_json::from_value(item["selected_features"].clone()).unwrap();
                let idx=expected.iter().zip(&actual.selected_features).position(|(a,b)|a!=b)
                    .unwrap_or(expected.len().min(actual.selected_features.len()));
                misses.push((i,idx,actual.selected_features.get(idx).cloned(),expected.get(idx).cloned(),actual.model_targets,actual.replacements));
            }
        }
        eprintln!("selection parity: {}/{}; misses: {misses:?}",fixture.len()-misses.len(),fixture.len());
        assert!(misses.is_empty(),"selection oracle differs");
        assert!(njd_misses.is_empty(),"selected features to native NJD differs: {njd_misses:?}");
    }


    #[test]
    #[ignore = "requires the pinned local OpenJTalk probe, dictionary and selection oracle"]
    fn default_features_match_official_oracle() {
        let path=|name:&str|std::path::PathBuf::from(std::env::var_os(name).unwrap());
        let fixture:Vec<serde_json::Value>=serde_json::from_slice(
            &std::fs::read(path("AIVIS_TSQYOMI_SELECTION_FIXTURE")).unwrap()).unwrap();
        assert!(fixture.len()>=46);
        let exe=path("AIVIS_TSQYOMI_GRAPH_EXE");
        let dictionary=path("AIVIS_TSQYOMI_GRAPH_DICT");
        for item in fixture {
            let text=item["text"].as_str().unwrap();
            let (normalized,features)=baseline(&exe,&dictionary,text).unwrap();
            assert_eq!(normalized,item["normalized_text"].as_str().unwrap(),"{text}");
            assert_eq!(serde_json::to_value(features).unwrap(),item["default_features"],"{text}");
        }
    }

    #[test]
    fn number_after_a_space_starts_a_new_group() {
        let mut graph=Graph::default();
        let features=[
            ("1","\u{540d}\u{8a5e},\u{6570},*,*,*,*,1,*,*,2/2,C3"),
            ("\u{3000}","\u{8a18}\u{53f7},\u{7a7a}\u{767d},*,*,*,*,*,*,*,*,*"),
            ("2","\u{540d}\u{8a5e},\u{6570},*,*,*,*,2,*,*,2/2,C3"),
        ];
        for (surface,feature) in features {
            graph.best.push(graph.nodes.len());
            graph.nodes.push(Node{span:None,status:0,word_cost:0,pos:0,left:0,right:0,dictionary:0,surface:surface.into(),feature:feature.into()});
        }
        let actual=graph.default_features();
        assert!(actual[0].ends_with(",C3"));
        assert!(actual[1].ends_with(",C3,0"));
        assert_eq!(actual.len(),2);
    }

    #[test]
    #[ignore = "requires the pinned local OpenJTalk probe, dictionary and upstream oracle"]
    fn candidates_match_official_graph() {
        let path=|name:&str|std::path::PathBuf::from(std::env::var_os(name).unwrap());
        let front=super::super::frontend::Frontend::open(
            path("AIVIS_TSQYOMI_V6_MODEL").parent().unwrap()).unwrap();
        let fixture:Vec<serde_json::Value>=serde_json::from_slice(
            &std::fs::read(path("AIVIS_TSQYOMI_GRAPH_FIXTURE")).unwrap()).unwrap();
        assert!(fixture.len()>=10);
        for item in fixture {
            let text=item["text"].as_str().unwrap();
            let actual=candidates(&path("AIVIS_TSQYOMI_GRAPH_EXE"),&path("AIVIS_TSQYOMI_GRAPH_DICT"),text,&front).unwrap();
            assert_eq!(serde_json::to_value(actual).unwrap(),item["projection"],"{text}");
        }
    }
}
#[cfg(test)]
#[test]
#[ignore = "requires independently compiled personal dictionary fixtures"]
fn compiled_personal_dictionary_matches_python() {
    let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).unwrap());
    let Some(fixtures) = std::env::var_os("AIVIS_PERSONAL_TEST_DIR").map(std::path::PathBuf::from) else {
        eprintln!("SKIP compiled fixtures: AIVIS_PERSONAL_TEST_DIR not configured");
        return;
    };
    let exe = path("AIVIS_TSQYOMI_GRAPH_EXE");
    let system = path("AIVIS_TSQYOMI_GRAPH_DICT");
    let manifest = path("AIVIS_TSQYOMI_BUNDLED_MANIFEST");
    let model = path("AIVIS_TSQYOMI_V6_MODEL");
    let front = super::frontend::Frontend::open(model.parent().unwrap()).unwrap();
    let mut native = super::NativeTsqyomi::open(&model, 4).unwrap();
    let oracle: Vec<serde_json::Value> = serde_json::from_slice(
        &std::fs::read(fixtures.join("personal-fixture-oracle.json")).unwrap()).unwrap();
    assert_eq!(oracle.len(), 4);
    let one = "\u{96e8}\u{304c}\u{964d}\u{308a}\u{307e}\u{3057}\u{305f}";
    let two = format!("{one}\u{3002}{one}");
    let surface = "\u{964d}\u{308a}";
    let readings = |rows: Vec<String>| -> Vec<String> {
        rows.iter().filter_map(|row| {
            let parts: Vec<_> = row.split(',').collect();
            if parts.first() == Some(&surface) {
                Some(parts[9].to_string())
            } else {None}
        }).collect()
    };
    for entry in oracle {
        let case = entry["case"].as_str().unwrap();
        let profile = entry["profile"].as_str().unwrap();
        let is_shared = profile == "shared";
        let personal = fixtures.join(format!("{case}.dic"));
        let shared = is_shared.then_some(manifest.as_path());
        let registration = RegisteredDictionaries::open(&exe,&system,shared,Some(&personal)).unwrap();
        let compiler_test=std::env::var_os("AIVIS_COMPILE_TEST").is_some();
        let parent=CompileStage::create(&fixtures).unwrap();
        let unicode_dir=parent.0.join("\u{8f9e}\u{66f8} stage");
        fs::create_dir(&unicode_dir).unwrap();
        let source=personal.with_extension("csv");
        let original=fs::read(&source).unwrap();
        let lf=String::from_utf8(original.clone()).unwrap().replace("\r\n","\n");
        let csv=if is_shared {lf.replace('\n',"\r\n").into_bytes()} else {lf.into_bytes()};
        let invalid_csv=String::from_utf8(csv.clone()).unwrap().lines().next().unwrap().replace("823,823","823,824");
        let staged=compiler_test.then(||{
            let before=fs::read_dir(&unicode_dir).unwrap().count();
            let malformed=format!("{}\n{}\n",String::from_utf8_lossy(&csv).trim_end(),invalid_csv);
            assert!(compile_personal_dictionary(&exe,&system,shared,malformed.as_bytes(),&unicode_dir).is_err());
            let missing=fixtures.join("missing-manifest-for-regression.txt");
            assert!(compile_personal_dictionary(&exe,&system,Some(&missing),&csv,&unicode_dir).is_err());
            assert_eq!(fs::read_dir(&unicode_dir).unwrap().count(),before);
            let current=compile_personal_dictionary(&exe,&system,shared,&csv,&unicode_dir).unwrap();
            assert!(current.path().is_file());
            let other=compile_personal_dictionary(&exe,&system,shared,&csv,&unicode_dir).unwrap();
            assert_ne!(current.path(),other.path());
            drop(other);
            assert_eq!(fs::read_dir(&unicode_dir).unwrap().count(),1);
            current
        });
        for (route, text, count) in [("whole",one,1),("segmented",two.as_str(),2)] {
            let refrow = &entry["rows"][route];
            let g = read_graph(&exe,&system,registration.users.as_deref(),text).unwrap();
            if let Some(staged)=&staged {
                let a=read_graph(&exe,&system,staged.registration().users.as_deref(),text).unwrap();
                assert_eq!(a.default_features(),g.default_features());
                assert_eq!(a.edges,g.edges);
                assert_eq!(a.best,g.best);
                assert_eq!(a.nodes.len(),g.nodes.len());
                for (u,v) in a.nodes.iter().zip(&g.nodes) {
                    assert_eq!((u.dictionary,u.span,&u.surface,&u.feature),(v.dictionary,v.span,&v.surface,&v.feature));
                }
                assert_eq!(staged.registration().protected_dictionaries,registration.protected_dictionaries);
            }
            let spans = front.surface_spans(&g.text);
            let segments = super::surface::processing_segments(&g.text,&spans);
            assert_eq!(segments.len(), count);
            assert_eq!(registration.protected_dictionaries,
                HashSet::from([refrow["native_id"].as_u64().unwrap() as u8]));
            let base = readings(g.default_features());
            for protected in [false,true] {
                let active=staged.as_ref().map(|x|x.registration()).unwrap_or(&registration);
                let selection = if protected {
                    select_features_with_registered_dictionaries(&exe,&system,active,text,&front,&mut native)
                } else {
                    select_features_with_user_dictionaries(&exe,&system,active.users.as_deref(),text,&front,&mut native)
                }.unwrap();
                let selected = readings(selection.selected_features);
                let o = &refrow["oracle"][if protected {"True"} else {"False"}];
                assert_eq!(serde_json::json!(base),o["raw"],"{case} {profile} {route}");
                assert_eq!(serde_json::json!(selected),o["selected"],"{case} {profile} {route} protected={protected}");
            }
            eprintln!("Matched Python: {case}/{profile}/{route}, both protection settings, native compile={compiler_test}");
        }
        drop(staged);
        assert_eq!(fs::read(&source).unwrap(),original);
        assert_eq!(fs::read_dir(unicode_dir).unwrap().count(),0);
    }
    let shared = read_bundled_manifest(&manifest).unwrap();
    let duplicate = Path::new(shared.split(',').next().unwrap());
    let bogus = fixtures.join("invalid.dic");
    std::fs::write(&bogus,b"not a MeCab dictionary").unwrap();
    for bad in [Path::new(""),Path::new("not a path,missing.dic"),duplicate,&bogus,&fixtures.join("missing.dic")] {
        assert!(RegisteredDictionaries::open(&exe,&system,Some(&manifest),Some(bad)).is_err(),"{bad:?}");
    }
    let over_limit=vec![duplicate.to_string_lossy();256].join(",");
    assert!(check_dictionaries(&exe,&system,Some(&over_limit)).is_err());
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned local dictionaries and official synthetic lifecycle data"]
fn user_dictionary_store_roundtrip_with_native_compiler() {
    use crate::user_dictionary_store::{Store,Edit};
    let Some(root)=std::env::var_os("AIVIS_STORAGE_TEST_ROOT").map(PathBuf::from) else {return;};
    let p=|key| PathBuf::from(std::env::var_os(key).unwrap());
    let exe=p("AIVIS_TSQYOMI_GRAPH_EXE");
    let system=p("AIVIS_TSQYOMI_GRAPH_DICT");
    let shared=p("AIVIS_TSQYOMI_BUNDLED_MANIFEST");
    let oracle:serde_json::Value=serde_json::from_slice(&fs::read(p("AIVIS_STORAGE_LIFECYCLE")).unwrap()).unwrap();
    let profile=CompileStage::create(&root).unwrap();
    let id="44000000-0000-4000-8000-000000000001";
    enum Ready {Shared(RegisteredDictionaries),Personal(StagedPersonalDictionary)}
    impl Ready {fn dic(&self)->&RegisteredDictionaries {
        match self { Self::Shared(d)=>d,Self::Personal(x)=>x.registration() }
    }}
    let build=|csv:&str| -> Result<Ready> {
        if csv.is_empty() {return Ok(Ready::Shared(RegisteredDictionaries::open(&exe,&system,Some(&shared),None)?));}
        Ok(Ready::Personal(compile_personal_dictionary(&exe,&system,Some(&shared),csv.as_bytes(),&profile.0)?))
    };
    let text=oracle["simple"]["surface"].as_str().unwrap();
    let reading=|native:&Ready,expected:&str| {
        let dic=native.dic();
        let g=read_graph(&exe,&system,dic.users.as_deref(),text).unwrap();
        let personal:Vec<_>=g.nodes.iter().filter(|n|n.dictionary==39 && n.surface==text).collect();
        assert_eq!(personal.len(),1);
        assert_eq!(personal[0].feature.split(',').nth(8).unwrap(),expected);
        assert_eq!(dic.protected_dictionaries,HashSet::from([39]));
    };
    let mut store=Store::open(&profile.0,build).unwrap();
    assert!(matches!(store.ready(),Ready::Shared(_)));
    store.edit(Edit::Add{uuid:id.into(),word:&oracle["simple"]},build).unwrap();
    let original=oracle["simple"]["pronunciation"][0].as_str().unwrap();
    reading(store.ready(),original);
    let previous=fs::read(profile.0.join("user_dictionary.json")).unwrap();
    let mut updated=oracle["simple"].clone();
    let new="\u{30b5}\u{30af}\u{30db}\u{30a6}";
    updated["yomi"]=serde_json::json!([new]);updated["pronunciation"]=serde_json::json!([new]);
    let failure=store.edit(Edit::Update{uuid:id,word:&updated},|_| -> std::result::Result<Ready,&'static str>{Err("injected compiler failure")});
    assert!(failure.is_err());
    assert_eq!(fs::read(profile.0.join("user_dictionary.json")).unwrap(),previous);
    reading(store.ready(),original);
    store.edit(Edit::Update{uuid:id,word:&updated},build).unwrap();
    reading(store.ready(),new);
    drop(store);
    let mut after=Store::open(&profile.0,build).unwrap();
    reading(after.ready(),new);
    after.edit(Edit::Delete{uuid:id},build).unwrap();
    assert!(matches!(after.ready(),Ready::Shared(_)));
    assert!(after.entries().is_empty());
    drop(after);
    assert!(matches!(Store::open(&profile.0,build).unwrap().ready(),Ready::Shared(_)));
}
