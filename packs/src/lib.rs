//! The model to run when none is named: the best pack already on this machine, else one of unsloth's or
//! ISTA-DASLab's GSQ-RCO packs, downloaded. A pack named (`moter UD-IQ2_XXS`) is the one on this machine, or
//! downloaded; `moter models` lists them all. Ported from mote's src/models.zig.
//!
//! The packs are looked for where mote looks, and downloaded where mote downloads them (`~/.mote/models`), so the
//! two share what either has fetched. curl does the download, through `sys::run` (`posix_spawn`), as mote ran it.

/// What looking for packs can fail with. The names are Zig's.
#[derive(Debug)]
pub enum Error {
    NoHome,
    Gpu(cuda::Error),
}

#[derive(Clone, Copy)]
struct Source {
    repo: &'static str,
    /// The revision the sizes below are of.
    revision: &'static str,
    tower: &'static str,
    tower_bytes: u64,
    /// When set, every pack from this source shares one PLE n-gram table at this repo-relative path and stores its
    /// first shard at the repo root instead of under `<name>/`.
    shared_ple: Option<&'static str>,
}

const UNSLOTH: Source = Source {
    repo: "unsloth/Qwen4-35B-A3B-GGUF",
    revision: "85a51187d937d87d799be9a10fa30732ee31432c",
    tower: "mmproj-F16.gguf",
    tower_bytes: 899283200,
    shared_ple: None,
};

const GSQ_RCO: Source = Source {
    repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    revision: "97be0ad8caca2bdc547333da095d8551bc8019c2",
    tower: "mmproj-Qwen4-35B-A3B-BF16.gguf",
    tower_bytes: 902822048,
    shared_ple: Some("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
};

/// What the GPU holds besides a pack's weights: the vision tower, and a conversation and a prefill chunk at the
/// least (the context is fitted to the memory left, model.zig `Fit`).
const RESERVE: u64 =
    (if UNSLOTH.tower_bytes > GSQ_RCO.tower_bytes { UNSLOTH.tower_bytes } else { GSQ_RCO.tower_bytes }) + (1 << 30);
/// The last pack the downloader suggests: the ones after it are larger and no better.
const BEST: &str = "Q8_0";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Src {
    Unsloth,
    GsqRco,
}

/// A pack and its shards' bytes, the last of them the n-gram table: that one is read from disk as it is needed,
/// the others the GPU holds. `count` of the three `shards` are used.
struct Pack {
    source: Src,
    name: &'static str,
    shards: [u64; 3],
    count: usize,
}

impl Pack {
    fn source(&self) -> Source {
        match self.source {
            Src::Unsloth => UNSLOTH,
            Src::GsqRco => GSQ_RCO,
        }
    }

    fn weights(&self) -> u64 {
        let mut sum: u64 = 0;
        for i in 0..self.count - 1 {
            sum += self.shards[i];
        }
        sum
    }

    /// Bytes to download: the shards and the vision tower.
    fn total(&self) -> u64 {
        let mut sum: u64 = self.source().tower_bytes;
        for i in 0..self.count {
            sum += self.shards[i];
        }
        sum
    }
}

static PACKS: [Pack; 27] = [
    Pack { source: Src::Unsloth, name: "UD-IQ1_S", shards: [9752076384, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ1_M", shards: [10825818208, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ2_XXS", shards: [11876524128, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ2_XS", shards: [12954108000, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ2_S", shards: [14020075616, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ2_M", shards: [15092736096, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q2_K_XL", shards: [16161538144, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ3_XXS", shards: [17214963808, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ3_S", shards: [18288935008, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q3_K_XL", shards: [19360743520, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ4_XS", shards: [20516282464, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-IQ4_NL", shards: [21581766752, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q4_K_S", shards: [22655508576, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q4_K_M", shards: [23664328800, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q4_K_XL", shards: [24719106144, 11520258240, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q5_K_S", shards: [25898205792, 15360344256, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q5_K_M", shards: [27017822816, 15360344256, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q5_K_XL", shards: [27838636640, 15360344256, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q6_K", shards: [29186981984, 21760487616, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q6_K_XL", shards: [30450999392, 21760487616, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "Q8_0", shards: [38232743776, 21760487616, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "UD-Q8_K_XL", shards: [40530169952, 21760487616, 0], count: 2 },
    Pack { source: Src::Unsloth, name: "BF16", shards: [36113704416, 35736365888, 40960917696], count: 3 },
    Pack { source: Src::GsqRco, name: "GSQ-RCO-IQ2_S", shards: [13386391840, 21760487616, 0], count: 2 },
    Pack { source: Src::GsqRco, name: "GSQ-RCO-Q2_K_XL", shards: [14462927136, 21760487616, 0], count: 2 },
    Pack { source: Src::GsqRco, name: "GSQ-RCO-IQ3_XXS", shards: [15537914144, 21760487616, 0], count: 2 },
    Pack { source: Src::GsqRco, name: "GSQ-RCO-IQ3_S", shards: [16613949728, 21760487616, 0], count: 2 },
];

/// Where packs are kept, under the home directory: Mote's own, mlx-serve's, Hugging Face's cache, and LM Studio's.
const PLACES: [&str; 5] = [".mote/models", ".mlx-serve/models", ".cache/huggingface/hub", ".lmstudio/models", ".cache/lm-studio/models"];
/// Directories under a place a pack may lie: Hugging Face's cache has a file four down.
const DEPTH: usize = 4;

/// GiB, rounded to the nearest.
fn gib(bytes: u64) -> u64 {
    (bytes + (1 << 29)) >> 30
}

/// The first shard of the pack to run: pack `name`'s (one of `PACKS`, any case) if given, else the best on this
/// machine; either downloaded now if this machine has none.
pub fn pick(name: Option<&str>) -> Result<String, Error> {
    let scan = look()?;
    let want = match name {
        Some(want) => want,
        None => {
            return Ok(match &scan.path {
                Some(path) => path.clone(),
                None => download(&scan),
            });
        }
    };
    let mut chosen: Option<&'static Pack> = None;
    for p in PACKS.iter() {
        if same_text(p.name.as_bytes(), want.as_bytes()) {
            chosen = Some(p);
            break;
        }
    }
    let pack = match chosen {
        Some(p) => p,
        None => {
            sys::out(format!("No pack is named {}: `moter models` lists them.\n", want).as_bytes());
            std::process::exit(1);
        }
    };
    if let Some(path) = scan.has(pack) {
        return Ok(path);
    }
    sys::out(format!("{} is not on this machine: {} GB to download.\n", pack.name, gib(pack.total())).as_bytes());
    if !ask("Download it? [Y/n] ", b"y") {
        std::process::exit(1);
    }
    Ok(fetch(&scan.home, pack))
}

/// `moter models`: every pack, which this machine has and which it can hold, and on a terminal one to download.
pub fn list() -> Result<(), Error> {
    let scan = look()?;
    sys::out(
        format!(
            "Packs of Qwen4-35B-A3B from huggingface.co/{} and huggingface.co/{};\nthis machine's GPU can hold {} GB.\n\n",
            UNSLOTH.repo,
            GSQ_RCO.repo,
            scan.budget >> 30
        )
        .as_bytes(),
    );
    let _ = show(&scan);
    if !sys::is_terminal(0) {
        return Ok(());
    }
    if let Some(pack) = choose(None) {
        let _ = fetch(&scan.home, pack);
    }
    Ok(())
}

/// The packs under the places, a terminal told which directory is being walked.
fn look() -> Result<Scan, Error> {
    let home = match std::env::var("HOME") {
        Ok(home) => home,
        Err(_) => return Err(Error::NoHome),
    };
    let device = match cuda::Device::init() {
        Ok(device) => device,
        Err(e) => return Err(Error::Gpu(e)),
    };
    let working_set = device.recommended_max_working_set_size() as f64;
    let mut scan = Scan {
        home,
        budget: (working_set * model::WORKING_SET_SHARE) as u64,
        path: None,
        weights: 0,
        found: Vec::new(),
    };
    let tty = sys::is_terminal(1);
    for place in PLACES {
        let dir = format!("{}/{}", scan.home, place);
        looking(&dir);
        scan.walk(&dir, DEPTH);
    }
    if tty {
        sys::out(b"\r\x1b[K");
    }
    Ok(scan)
}

/// On a terminal, the directory about to be walked, when it exists.
fn looking(dir: &str) {
    if !sys::is_terminal(1) {
        return;
    }
    if std::fs::read_dir(dir).is_err() {
        return;
    }
    sys::out(format!("\rlooking in {}\x1b[K", dir).as_bytes());
}

/// The packs of this model under the places walked, the best of them so far: the largest the GPU can hold, else
/// the smallest.
struct Scan {
    home: String,
    budget: u64,
    path: Option<String>,
    weights: u64,
    /// Every pack found.
    found: Vec<String>,
}

impl Scan {
    /// Where pack `p` is on this machine, if it is: a first shard of its name.
    fn has(&self, p: &Pack) -> Option<String> {
        let mark = format!("-{}-00001-of-", p.name);
        for path in &self.found {
            if basename(path).contains(mark.as_str()) {
                return Some(path.clone());
            }
        }
        None
    }

    fn walk(&mut self, dir: &str, deeper: usize) {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return,
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            // A name that isn't UTF-8 can't be opened by the GGUF reader, which takes a `&str`.
            let name = match String::from_utf8(entry.file_name().into_encoded_bytes()) {
                Ok(name) => name,
                Err(_) => continue,
            };
            // A file is a pack's first shard, or all of it; a folder (or a link to one) may hold some.
            let gguf_name = name.ends_with(".gguf");
            let pack = gguf_name
                && !name.starts_with("mmproj")
                && !name.contains("-ngram-")
                && (!name.contains("-of-") || name.contains("-00001-of-"));
            let linked = match entry.file_type() {
                Ok(t) => t.is_dir() || t.is_symlink(),
                Err(_) => false,
            };
            let folder = !gguf_name && deeper > 0 && linked;
            if name.starts_with(".") || !(pack || folder) {
                continue;
            }
            let path = format!("{}/{}", dir, name);
            if pack {
                self.offer(path);
            } else {
                self.walk(&path, deeper - 1);
            }
        }
    }

    /// Takes the pack whose first shard is at `path` if it is this model's, whole, of tensor types the kernels
    /// decode, and better than the one held.
    fn offer(&mut self, path: String) {
        let arch = match gguf::architecture(&path) {
            Some(arch) => arch,
            None => return,
        };
        if arch.as_slice() != &b"qwen4exp"[..] {
            return;
        }
        let file = match gguf::File::open(&path) {
            Ok(file) => file,
            Err(_) => return,
        };
        if file.first_unsupported_tensor().is_some() {
            return;
        }
        let table_shard = match file.tensor("per_layer_token_embd.weight") {
            Some(table) => table.shard,
            None => return,
        };
        let mut weights: u64 = 0;
        for (shard, map) in file.maps().iter().enumerate() {
            if shard as u32 != table_shard {
                weights += map.len() as u64;
            }
        }
        self.found.push(path.clone());
        let fits = weights + RESERVE <= self.budget;
        let held = self.path.is_some() && self.weights + RESERVE <= self.budget;
        if self.path.is_none() || (fits && !held) || (fits == held && (weights > self.weights) == fits) {
            self.path = Some(path);
            self.weights = weights;
        }
    }
}

/// Lists unsloth's and ISTA-DASLab's GSQ-RCO packs against what the GPU can hold, and fetches the one chosen.
fn download(scan: &Scan) -> String {
    sys::out(
        format!(
            "No Qwen4-35B-A3B pack on this machine. Available packs from huggingface.co/{}\nand huggingface.co/{}; this machine's GPU can hold {} GB.\n\n",
            UNSLOTH.repo,
            GSQ_RCO.repo,
            scan.budget >> 30
        )
        .as_bytes(),
    );
    let suggested = show(scan);
    if !sys::is_terminal(0) {
        sys::out(b"\nName a model, or run moter in a terminal to download one.\n");
        std::process::exit(1);
    }
    match choose(suggested) {
        Some(pack) => fetch(&scan.home, pack),
        None => std::process::exit(1),
    }
}

/// Prints the packs, numbered, against what the GPU can hold and what this machine has: the number of the one to
/// suggest, the largest that fits up to `BEST`.
fn show(scan: &Scan) -> Option<usize> {
    let mut suggested: Option<usize> = None;
    for (i, pack) in PACKS.iter().enumerate() {
        let number = i + 1;
        let w = pack.weights();
        let fits = w + RESERVE <= scan.budget;
        let better = match suggested {
            None => true,
            Some(s) => w > PACKS[s - 1].weights() && PACKS[s - 1].name != BEST,
        };
        if fits && better {
            suggested = Some(number);
        }
        let line = format!(
            "  {:>2}  {:<16} {:>3} GB disk ({:>2} GB GPU)   {:<13}{}\n",
            number,
            pack.name,
            gib(pack.total()),
            gib(w),
            if fits { "fits" } else { "does not fit" },
            if scan.has(pack).is_some() { "on this machine" } else { "" }
        );
        sys::out(line.as_bytes());
    }
    suggested
}

/// The pack whose number is typed, `suggested` on Enter alone; `None` at the input's end, or on Enter alone with
/// none suggested.
fn choose(suggested: Option<usize>) -> Option<&'static Pack> {
    loop {
        match suggested {
            Some(number) => sys::out(format!("\nDownload which? [{}, {}] ", number, PACKS[number - 1].name).as_bytes()),
            None => sys::out(b"\nDownload which? (Enter: none) "),
        }
        let mut line = [0u8; 16];
        let n = sys::read_some(0, &mut line);
        if n <= 0 {
            return None;
        }
        let answer = trim(&line[..n as usize]);
        let number = if answer.is_empty() {
            match suggested {
                Some(number) => number,
                None => return None,
            }
        } else {
            match std::str::from_utf8(answer) {
                Ok(text) => match text.parse::<usize>() {
                    Ok(number) => number,
                    Err(_) => continue,
                },
                Err(_) => continue,
            }
        };
        if number >= 1 && number <= PACKS.len() {
            return Some(&PACKS[number - 1]);
        }
    }
}

/// Yes, from a terminal: Enter alone is `default`'s answer. No without a terminal.
fn ask(question: &str, default: &[u8]) -> bool {
    if !sys::is_terminal(0) {
        return false;
    }
    sys::out(question.as_bytes());
    let mut line = [0u8; 16];
    let n = sys::read_some(0, &mut line);
    if n <= 0 {
        return false;
    }
    let answer = trim(&line[..n as usize]);
    let said = if answer.is_empty() { default } else { answer };
    !said.is_empty() && said[0].to_ascii_lowercase() == b'y'
}

/// A file of the repo: where it goes, and where it is while it arrives.
struct File {
    name: String,
    bytes: u64,
    path: String,
    part: String,
}

/// The size of the file at `path`, `None` if there is none.
fn size(path: &str) -> Option<u64> {
    match std::fs::metadata(path) {
        Ok(m) => Some(m.len()),
        Err(_) => None,
    }
}

/// Makes the directories above the file at `path`. mote's `os.makeDirs`, which ignored failures too.
fn make_dirs(path: &str) {
    if let Some(slash) = path.rfind('/') {
        if slash > 0 {
            let _ = std::fs::create_dir_all(&path[..slash]);
        }
    }
}

/// Fetches `pack` into ~/.mote/models: its vision tower, its shards and its n-gram table, a part file going on
/// where it stopped. The first shard's path.
fn fetch(home: &str, pack: &Pack) -> String {
    let src = pack.source();
    let dir = format!("{}/.mote/models/{}", home, src.repo);
    // The tower first, the PLE n-gram table last: the pack is found on the next start once its last shard is here.
    let mut files: Vec<File> = Vec::new();
    files.push(File { name: src.tower.to_string(), bytes: src.tower_bytes, path: String::new(), part: String::new() });
    for shard in 1..=pack.count {
        let name = match src.shared_ple {
            Some(ple_name) => {
                if shard == pack.count {
                    ple_name.to_string()
                } else {
                    format!("Qwen4-35B-A3B-{}-{:05}-of-{:05}.gguf", pack.name, shard, pack.count)
                }
            }
            None => format!("{}/Qwen4-35B-A3B-{}-{:05}-of-{:05}.gguf", pack.name, pack.name, shard, pack.count),
        };
        files.push(File { name, bytes: pack.shards[shard - 1], path: String::new(), part: String::new() });
    }
    let mut missing: u64 = 0;
    for file in files.iter_mut() {
        file.path = format!("{}/{}", dir, file.name);
        file.part = format!("{}.part", file.path);
        if size(&file.path) != Some(file.bytes) {
            let have = match size(&file.part) {
                Some(n) => n,
                None => 0,
            };
            missing += file.bytes - if have < file.bytes { have } else { file.bytes };
        }
    }
    for file in &files {
        make_dirs(&file.path);
    }
    if let Some(free) = sys::free_bytes(&dir) {
        if free < missing {
            sys::out(
                format!(
                    "{} has {} GB free and the pack needs {} GB: make room, or make ~/.mote/models a link to a larger disk.\n",
                    dir,
                    free >> 30,
                    gib(missing)
                )
                .as_bytes(),
            );
            std::process::exit(1);
        }
    }
    for file in &files {
        if size(&file.path) == Some(file.bytes) {
            continue;
        }
        sys::out(format!("\n{}, {} GB\n", file.name, json::fixed64(file.bytes as f64 / (1u64 << 30) as f64, 1)).as_bytes());
        if let Some(n) = size(&file.part) {
            if n > file.bytes {
                let _ = std::fs::remove_file(&file.part);
            }
        }
        if size(&file.part) != Some(file.bytes) {
            let url = format!("https://huggingface.co/{}/resolve/{}/{}", src.repo, src.revision, file.name);
            // curl goes on where a part ends, and shows how far it is and how long it has to go.
            let args = [
                "curl".as_bytes(),
                "--fail".as_bytes(),
                "--location".as_bytes(),
                "--continue-at".as_bytes(),
                "-".as_bytes(),
                "--output".as_bytes(),
                file.part.as_bytes(),
                url.as_bytes(),
            ];
            let _ = sys::run("/usr/bin/curl", &args);
        }
        if size(&file.part) != Some(file.bytes) || std::fs::rename(&file.part, &file.path).is_err() {
            sys::out(format!("{} did not arrive whole: run moter again to go on with it.\n", file.name).as_bytes());
            std::process::exit(1);
        }
    }
    sys::out(b"\n");
    files[1].path.clone()
}

/// The last part of `path`, after its last `/`.
fn basename(path: &str) -> &str {
    match path.rfind('/') {
        Some(slash) => &path[slash + 1..],
        None => path,
    }
}

/// `s` without spaces, tabs and line ends at either end.
fn trim(s: &[u8]) -> &[u8] {
    let blank = |b: u8| b == b' ' || b == b'\t' || b == b'\r' || b == b'\n';
    let mut start = 0;
    let mut end = s.len();
    while start < end && blank(s[start]) {
        start += 1;
    }
    while end > start && blank(s[end - 1]) {
        end -= 1;
    }
    &s[start..end]
}

/// Whether `a` and `b` are the same text but for the case of ASCII letters. Zig's `std.ascii.eqlIgnoreCase`.
fn same_text(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].to_ascii_lowercase() != b[i].to_ascii_lowercase() {
            return false;
        }
    }
    true
}
