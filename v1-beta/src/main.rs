// R17 1.0 beta: clean Rust rewrite of the v0.9 direction. Std only.
//
// Base: subject, placement, chain, adjudication.
// Meaning is placement / connection / chain movement, not the word.
// Learning is carving meaning links through interaction.
// CPU is the base. GPU is an optional accelerator hook, never exclusive.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const VERSION: &str = "1.0.0-beta.1";

// ---- semantic board coordinates (9x9, Japanese and English same place) ----
fn board_coord(word: &str) -> Option<(i32, i32)> {
    const ROWS: [&str; 18] = [
        "混沌 真実 価値 概念 本質 未知 意味 構造 現象",
        "競技 捜査 経済 芸術 哲学 分野 文学 数学 科学",
        "実力 記録 貨幣 作品 命題 保存 小説 公式 論文",
        "嫌悪 驚愕 欲望 激情 混乱 感情 不安 拒絶 恐怖",
        "矛盾 不和 掠奪 洗脳 支配 妨害 回避 固定 汚染",
        "挑戦 推理 文脈 思索 構築 分析 想像 計算 観測",
        "変化 参照 評価 表現 提示 行動 交流 証明 確認",
        "運動 披露 格付 成熟 定義 利用 伝達 学習 開発",
        "決着 解決 取引 感動 統治 結果 安心 安定 対処",
        "chaos truth value concept essence unknown meaning structure phenomenon",
        "contest investigation economy art philosophy field literature mathematics science",
        "ability record currency work proposition preservation novel formula paper",
        "aversion astonishment desire passion confusion emotion anxiety rejection fear",
        "contradiction discord plunder brainwashing domination obstruction avoidance fixation contamination",
        "challenge reasoning context contemplation construction analysis imagination calculation observation",
        "change reference evaluation expression presentation action exchange proof confirmation",
        "movement disclosure rating maturity definition use transmission learning development",
        "settlement resolution transaction inspiration governance result relief stability coping",
    ];
    for (r, row) in ROWS.iter().enumerate() {
        for (c, w) in row.split_whitespace().enumerate() {
            if w == word {
                return Some(((r % 9) as i32, c as i32));
            }
        }
    }
    None
}

// ---- tokenize, keeping symbols as nodes ----
fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '\'' {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if !ch.is_whitespace() {
                out.push(ch.to_string());
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

// ---- chain movement on the board ----
#[derive(Clone, Debug)]
struct Movement {
    centroid: Option<(f64, f64)>,
    direction: Option<(i32, i32)>,
    row_transitions: Vec<i32>,
    path_length: f64,
}

fn chain_movement(tokens: &[String]) -> Movement {
    let pts: Vec<(i32, i32)> = tokens.iter().filter_map(|t| board_coord(t)).collect();
    if pts.is_empty() {
        return Movement { centroid: None, direction: None, row_transitions: vec![], path_length: 0.0 };
    }
    let cy = pts.iter().map(|p| p.0 as f64).sum::<f64>() / pts.len() as f64;
    let cx = pts.iter().map(|p| p.1 as f64).sum::<f64>() / pts.len() as f64;
    let mut path = 0.0;
    let mut rows = Vec::new();
    for w in pts.windows(2) {
        let dy = (w[1].0 - w[0].0) as f64;
        let dx = (w[1].1 - w[0].1) as f64;
        path += (dy * dy + dx * dx).sqrt();
        rows.push(w[1].0 - w[0].0);
    }
    let direction = if pts.len() >= 2 {
        Some((pts[pts.len() - 1].0 - pts[0].0, pts[pts.len() - 1].1 - pts[0].1))
    } else {
        None
    };
    Movement { centroid: Some((cy, cx)), direction, row_transitions: rows, path_length: path }
}

// ---- directed adjacency links ----
struct Links {
    adj: HashMap<String, HashMap<String, f64>>,
    strongest: f64,
    count: usize,
}

impl Links {
    fn new() -> Self {
        Links { adj: HashMap::new(), strongest: 1.0, count: 0 }
    }
    fn add(&mut self, a: &str, b: &str, v: f64) {
        let e = self.adj.entry(a.to_string()).or_default();
        if !e.contains_key(b) {
            self.count += 1;
        }
        e.insert(b.to_string(), v);
        if v > self.strongest {
            self.strongest = v;
        }
    }
    fn carve(&mut self, pairs: &[(String, String)]) {
        // Carving strength is relative, never an absolute number.
        let step = 0.1 * self.strongest;
        for (a, b) in pairs {
            if a == b {
                continue;
            }
            let cur = self.adj.get(a).and_then(|m| m.get(b)).copied().unwrap_or(0.0);
            let v = cur * 0.99 + step;
            self.add(a, b, v);
        }
    }
}

// ---- provisional placeholder for an unknown concept ----
#[derive(Clone, Debug)]
struct Placeholder {
    id: String,
    base: String,
    name: String,
    near_names: Vec<String>,
    formal: bool, // false until a subject explicitly resolves it
    shifted_mark: bool,
    path: Option<Movement>,
    history: Vec<String>,
}

fn near_names(base: &str) -> Vec<String> {
    let mut names = Vec::new();
    if base.ends_with('e') && base.len() > 2 {
        names.push(format!("{}ing", &base[..base.len() - 1]));
    }
    for suf in ["ing", "ed", "er", "ness", "ly", "s"] {
        names.push(format!("{}{}", base, suf));
    }
    names
}

struct PlaceholderBook {
    items: Vec<Placeholder>,
    counter: usize,
}

impl PlaceholderBook {
    fn new() -> Self {
        PlaceholderBook { items: Vec::new(), counter: 0 }
    }
    // Secure a place for an unknown concept. Same notation arriving by a
    // different direction is a different provisional concept; the board
    // match history separates them. Direction closeness, not exact
    // history equality, decides sameness.
    fn place(&mut self, base: &str, path: Option<Movement>) -> usize {
        for (i, item) in self.items.iter_mut().enumerate() {
            if item.base == base && !item.formal {
                let same_dir = match (&item.path, &path) {
                    (Some(a), Some(b)) => match (a.direction, b.direction) {
                        (Some(d1), Some(d2)) => {
                            let dot = (d1.0 * d2.0 + d1.1 * d2.1) as f64;
                            let n1 = ((d1.0 * d1.0 + d1.1 * d1.1) as f64).sqrt();
                            let n2 = ((d2.0 * d2.0 + d2.1 * d2.1) as f64).sqrt();
                            n1 == 0.0 || n2 == 0.0 || dot / (n1 * n2) > 0.5
                        }
                        _ => true,
                    },
                    _ => true,
                };
                if same_dir {
                    return i;
                }
                item.shifted_mark = true;
                break;
            }
        }
        self.counter += 1;
        self.items.push(Placeholder {
            id: format!("X{}", self.counter),
            base: base.to_string(),
            name: base.to_string(),
            near_names: near_names(base),
            formal: false,
            shifted_mark: false,
            path,
            history: vec![base.to_string()],
        });
        self.items.len() - 1
    }
    fn mark_shifted(&mut self, word: &str, path: Option<Movement>) {
        let i = self.place(word, path);
        self.items[i].shifted_mark = true;
    }
}

// ---- state io (reads v0.9 foundation.json links, writes its own) ----
fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn load_links(path: &Path) -> (String, Links) {
    let text = fs::read_to_string(path).unwrap_or_default();
    let center = extract_string(&text, "\"center\"").unwrap_or_else(|| "DEG17".to_string());
    let mut links = Links::new();
    // Scan ["a","b",v] triples inside the links array.
    if let Some(start) = text.find("\"links\"") {
        let rest = &text[start..];
        let mut chars = rest.char_indices().peekable();
        let mut strings: Vec<String> = Vec::new();
        let mut number: Option<f64> = None;
        while let Some((i, ch)) = chars.next() {
            if ch == '"' {
                let mut s = String::new();
                let mut esc = false;
                for (_, c) in chars.by_ref() {
                    if esc {
                        s.push(c);
                        esc = false;
                    } else if c == '\\' {
                        esc = true;
                    } else if c == '"' {
                        break;
                    } else {
                        s.push(c);
                    }
                }
                if s != "links" {
                    strings.push(s);
                }
            } else if ch.is_ascii_digit() || ch == '-' {
                let mut num = String::new();
                num.push(ch);
                while let Some(&(_, c)) = chars.peek() {
                    if c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+' {
                        num.push(c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let _ = i;
                number = num.parse::<f64>().ok();
                if strings.len() >= 2 {
                    if let Some(v) = number.take() {
                        let b = strings.pop().unwrap();
                        let a = strings.pop().unwrap();
                        links.add(&a, &b, v);
                        links.add(&b, &a, v); // old state was undirected
                    }
                }
            } else if ch == ']' && strings.is_empty() {
                // keep scanning; nested arrays close often
            }
        }
    }
    (center, links)
}

fn extract_string(text: &str, key: &str) -> Option<String> {
    let i = text.find(key)?;
    let rest = &text[i + key.len()..];
    let start = rest.find('"')? + 1;
    let end = rest[start..].find('"')? + start;
    Some(rest[start..end].to_string())
}

fn save_state(path: &Path, center: &str, links: &Links, book: &PlaceholderBook, log: &[Movement]) {
    let mut s = String::new();
    s.push_str(&format!("{{\"version\":\"{}\",\"foundation\":{{\"center\":\"{}\",\"links\":[", VERSION, json_escape(center)));
    let mut first = true;
    for (a, m) in &links.adj {
        for (b, v) in m {
            if !first {
                s.push(',');
            }
            first = false;
            s.push_str(&format!("[\"{}\",\"{}\",{}]", json_escape(a), json_escape(b), v));
        }
    }
    s.push_str("]},\"placeholders\":[");
    for (i, p) in book.items.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"id\":\"{}\",\"base\":\"{}\",\"name\":\"{}\",\"formal\":{},\"shifted_mark\":{}}}",
            p.id, json_escape(&p.base), json_escape(&p.name), p.formal, p.shifted_mark
        ));
    }
    s.push_str("],\"movement_log\":[");
    for (i, m) in log.iter().rev().take(1000).collect::<Vec<_>>().iter().rev().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let dir = match m.direction {
            Some(d) => format!("[{},{}]", d.0, d.1),
            None => "null".to_string(),
        };
        s.push_str(&format!("{{\"direction\":{},\"path_length\":{}}}", dir, m.path_length));
    }
    s.push_str("]}");
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(path, s);
}

// ---- one learning / reply cycle: hear -> carve -> trace -> reply -> carve ----
fn cycle(
    text: &str,
    center: &str,
    links: &mut Links,
    book: &mut PlaceholderBook,
    log: &mut Vec<Movement>,
) -> Vec<String> {
    let tokens = tokenize(text);
    let mut pairs: Vec<(String, String)> = tokens.windows(2).map(|w| (w[0].clone(), w[1].clone())).collect();
    for t in &tokens {
        if t != center {
            pairs.push((center.to_string(), t.clone()));
        }
    }
    links.carve(&pairs);
    let movement = chain_movement(&tokens);
    if book.items.len() < 1000 {
        for t in &tokens {
            if board_coord(t).is_none() && t.chars().all(|c| c.is_alphabetic()) {
                book.place(t, Some(movement.clone()));
            }
        }
    }
    log.push(movement.clone());

    let recent_dir = log.iter().rev().find_map(|m| m.direction.filter(|d| *d != (0, 0)));
    let last_pt = tokens.iter().rev().find_map(|t| board_coord(t));
    let mut scores: HashMap<String, f64> = HashMap::new();
    for t in &tokens {
        if let Some(neigh) = links.adj.get(t) {
            for (b, v) in neigh {
                if b == center || tokens.contains(b) {
                    continue;
                }
                let mut score = *v;
                if let (Some(dir), Some(lp), Some(bp)) = (recent_dir, last_pt, board_coord(b)) {
                    let dy = (bp.0 - lp.0) as f64;
                    let dx = (bp.1 - lp.1) as f64;
                    let norm = (dy * dy + dx * dx).sqrt().max(1.0);
                    let dnorm = ((dir.0 * dir.0 + dir.1 * dir.1) as f64).sqrt().max(1.0);
                    let cos = (dy * dir.0 as f64 + dx * dir.1 as f64) / (norm * dnorm);
                    score = v * (1.0 + 0.5 * cos);
                    if cos < -0.5 && book.items.len() < 1000 {
                        book.mark_shifted(b, Some(movement.clone()));
                    }
                }
                let e = scores.entry(b.clone()).or_insert(-1.0);
                if score > *e {
                    *e = score;
                }
            }
        }
    }
    let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let reply: Vec<String> = ranked.into_iter().take(8).map(|(w, _)| w).collect();
    if !reply.is_empty() {
        let rp: Vec<(String, String)> = reply.windows(2).map(|w| (w[0].clone(), w[1].clone())).collect();
        links.carve(&rp);
        log.push(chain_movement(&reply));
    }
    reply
}

fn collect_documents(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                collect_documents(&p, out);
            } else {
                out.push(p);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut state = PathBuf::from("state/foundation.json");
    let mut documents = PathBuf::from("documents");
    let mut once: Option<String> = None;
    let mut auto = false;
    let mut epochs = 1usize;
    let mut start = 1usize;
    let mut save_every = 20usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--state" => { i += 1; state = PathBuf::from(&args[i]); }
            "--documents" => { i += 1; documents = PathBuf::from(&args[i]); }
            "--once" => { i += 1; once = Some(args[i].clone()); }
            "--auto" => auto = true,
            "--epochs" => { i += 1; epochs = args[i].parse().unwrap_or(1); }
            "--start" => { i += 1; start = args[i].parse().unwrap_or(1); }
            "--save-every" => { i += 1; save_every = args[i].parse().unwrap_or(20); }
            "--version" => { println!("r17 {}", VERSION); return; }
            _ => {}
        }
        i += 1;
    }

    #[cfg(feature = "gpu")]
    eprintln!("gpu feature on: CPU base path, GPU accelerator hook present");

    let (center, mut links) = load_links(&state);
    let mut book = PlaceholderBook::new();
    let mut log: Vec<Movement> = Vec::new();
    println!("ordinary learning v{}: center={} links={}", VERSION, center, links.count);

    if auto {
        let mut files = Vec::new();
        collect_documents(&documents, &mut files);
        for epoch in 1..=epochs {
            for (idx, file) in files.iter().enumerate() {
                let idx = idx + 1;
                if idx < start {
                    continue;
                }
                if let Ok(text) = fs::read_to_string(file) {
                    let words: Vec<&str> = text.split_whitespace().collect();
                    if words.is_empty() {
                        cycle(&text, &center, &mut links, &mut book, &mut log);
                    } else {
                        for chunk in words.chunks(200) {
                            cycle(&chunk.join(" "), &center, &mut links, &mut book, &mut log);
                        }
                    }
                }
                println!("epoch {} [{}/{}] links={}", epoch, idx, files.len(), links.count);
                if save_every > 0 && idx % save_every == 0 {
                    save_state(&state, &center, &links, &book, &log);
                }
            }
            save_state(&state, &center, &links, &book, &log);
        }
        println!("automatic learning done, links: {}", links.count);
        return;
    }
    if let Some(text) = once {
        let reply = cycle(&text, &center, &mut links, &mut book, &mut log);
        println!("reply candidates: {:?}", reply);
        save_state(&state, &center, &links, &book, &log);
        return;
    }
    // interactive
    let stdin = std::io::stdin();
    loop {
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let text = line.trim();
        if text.is_empty() || text == "quit" || text == "exit" {
            break;
        }
        let reply = cycle(text, &center, &mut links, &mut book, &mut log);
        if reply.is_empty() {
            println!("(no trace yet)");
        } else {
            println!("{}", reply.join(" "));
        }
        save_state(&state, &center, &links, &book, &log);
    }
}
