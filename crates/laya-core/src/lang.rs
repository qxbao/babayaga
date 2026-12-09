//! Dependency-light Unicode script and language router matching `laya/lang.py` and
//! `laya/router.py`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::char::canonical_combining_class;

pub const BUNDLE_REPO: &str = "convaiinnovations/laya";

const ENGLISH_SUBTAGS: &[&str] = &["en", "eng", "english"];
const LANGUAGE_AGNOSTIC_CODES: &[&str] = &["c", "posix", "und", "zxx", "mul"];

const WORKFLOW_AGENT_TRACE: &[&str] = &["action", "needs_review", "outcome", "risk", "urgency"];
const WORKFLOW_CUSTOMER_SERVICE: &[&str] =
    &["action", "category", "churn_risk", "needs_human", "urgency"];
const WORKFLOW_INVOICE: &[&str] = &[
    "discrepancy_severity",
    "disposition",
    "duplicate",
    "matches_order",
    "urgency",
];
const WORKFLOW_SECURITY: &[&str] = &[
    "credential_compromise",
    "disposition",
    "severity",
    "true_positive",
    "urgency",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecision {
    pub model: String,
    pub adapter: Option<String>,
    pub repo: String,
    pub reason: String,
}

pub fn normalise_builtin_model(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "english" | "en" | "laya" | "default" => Some("english"),
        "multilingual"
        | "multi"
        | "ml"
        | "laya-multilingual"
        | "convaiinnovations/laya-multilingual" => Some("multilingual"),
        "typed-decisions"
        | "typed"
        | "typed_decisions"
        | "laya-typed-decisions"
        | "decisions"
        | "convaiinnovations/laya-typed-decisions" => Some("typed-decisions"),
        _ => None,
    }
}

pub fn default_repo_for(model: &str) -> String {
    match model {
        "english" => "convaiinnovations/laya".into(),
        "multilingual" => "convaiinnovations/laya/multilingual".into(),
        "typed-decisions" => "convaiinnovations/laya/typed-decisions".into(),
        other => other.into(),
    }
}

fn english_from_code(raw: &str) -> Option<bool> {
    let code = raw.trim().to_ascii_lowercase();
    if code.is_empty() {
        return None;
    }
    let before_dot = code.split('.').next().unwrap_or("");
    let normalized = before_dot.replace('_', "-");
    let primary = normalized.split('-').next().unwrap_or("");
    if primary.is_empty() || LANGUAGE_AGNOSTIC_CODES.contains(&primary) {
        return None;
    }
    Some(ENGLISH_SUBTAGS.contains(&primary))
}

fn match_typed_workflow<'a>(question_ids: &[&'a str]) -> Option<&'static str> {
    if question_ids.len() != 5 {
        return None;
    }
    let mut sorted = [
        question_ids[0],
        question_ids[1],
        question_ids[2],
        question_ids[3],
        question_ids[4],
    ];
    sorted.sort_unstable();
    if sorted == WORKFLOW_AGENT_TRACE {
        Some("agent_trace_observability")
    } else if sorted == WORKFLOW_CUSTOMER_SERVICE {
        Some("customer_service")
    } else if sorted == WORKFLOW_INVOICE {
        Some("invoice_processing")
    } else if sorted == WORKFLOW_SECURITY {
        Some("security_incidents")
    } else {
        None
    }
}

/// Route a state + questions to `(base_model, optional_adapter)` matching `laya/router.py`.
pub fn route_request(
    state: &Value,
    question_ids: &[&str],
    explicit_model: Option<&str>,
    task: Option<&str>,
    lang: Option<&str>,
    lang_guess: Option<&str>,
    auto_task_detection: bool,
    default_model: &str,
) -> RouteDecision {
    let mut adapter: Option<String> = None;

    if let Some(m_raw) = explicit_model {
        let trimmed = m_raw.trim();
        let (base_part, adapter_part) = match trimmed.split_once(':') {
            Some((b, a)) => (b.trim(), (!a.trim().is_empty()).then(|| a.trim().to_string())),
            None => (trimmed, None),
        };
        adapter = adapter_part;
        let lower = base_part.to_ascii_lowercase();
        if !lower.is_empty() && lower != BUNDLE_REPO && !lower.starts_with("jev-") && lower != "auto"
        {
            let resolved = normalise_builtin_model(base_part)
                .map(str::to_string)
                .unwrap_or_else(|| base_part.to_string());
            return RouteDecision {
                repo: default_repo_for(&resolved),
                reason: format!("explicit model='{trimmed}'"),
                model: resolved,
                adapter,
            };
        }
    }

    if let Some(t) = task {
        let norm = t.trim().to_ascii_lowercase().replace('-', "_");
        let resolved = if norm == "typed_decisions" {
            "typed-decisions".to_string()
        } else {
            normalise_builtin_model(t)
                .map(str::to_string)
                .unwrap_or_else(|| t.trim().to_string())
        };
        return RouteDecision {
            repo: default_repo_for(&resolved),
            reason: format!("explicit task='{t}'"),
            model: resolved,
            adapter,
        };
    }

    if auto_task_detection
        && let Some(wf) = match_typed_workflow(question_ids)
    {
        return RouteDecision {
            model: "typed-decisions".into(),
            adapter,
            repo: default_repo_for("typed-decisions"),
            reason: format!("question ids match the '{wf}' typed-decisions workflow"),
        };
    }

    if let Some(l) = lang
        && let Some(is_en) = english_from_code(l)
    {
        let m = if is_en { "english" } else { "multilingual" };
        return RouteDecision {
            model: m.into(),
            adapter,
            repo: default_repo_for(m),
            reason: format!("explicit lang='{l}'"),
        };
    }

    if let Some(lg) = lang_guess
        && let Some(is_en) = english_from_code(lg)
    {
        let m = if is_en { "english" } else { "multilingual" };
        return RouteDecision {
            model: m.into(),
            adapter,
            repo: default_repo_for(m),
            reason: format!(
                "lang_guess: the caller identified this as {} text",
                if is_en { "English" } else { "non-English" }
            ),
        };
    }

    let det = LanguageDetection::analyse(state);
    let (model, reason) = if det.script == "unknown" {
        (
            default_model.to_string(),
            format!("no letters detected in state; using default ({default_model})"),
        )
    } else if det.script != "latin" {
        (
            "multilingual".to_string(),
            format!(
                "non-Latin script ({}, {:.0}% of letters); the English checkpoint cannot read it",
                det.script,
                100.0 * det.non_latin_fraction
            ),
        )
    } else if !det.is_english {
        let why = if let Some(ref lg) = det.language {
            format!("Latin script but language looks like '{lg}', not English")
        } else {
            format!(
                "Latin script, language not identified but {:.0}% non-English letters; not safe for the English checkpoint",
                100.0 * det.diacritic_rate
            )
        };
        ("multilingual".to_string(), why)
    } else if det.language_undecided {
        (
            default_model.to_string(),
            format!(
                "Latin script, language not identified and no non-English letters; using default ({default_model})"
            ),
        )
    } else {
        ("english".to_string(), "English Latin text".to_string())
    };

    RouteDecision {
        repo: default_repo_for(&model),
        model,
        adapter,
        reason,
    }
}

pub fn warmup_language_tables() {
    LazyLock::force(&TABLES);
}

pub struct LanguageDetection;

#[derive(Debug, Clone, PartialEq)]
pub struct LanguageAnalysis {
    pub script: String,
    pub language: Option<String>,
    pub is_english: bool,
    pub language_undecided: bool,
    pub diacritic_rate: f64,
    pub non_latin_fraction: f64,
    pub mixed_segment: Option<String>,
}

const SCRIPT_RANGES: &[(&str, &[(u32, u32)])] = &[
    ("greek", &[(0x0370, 0x03FF), (0x1F00, 0x1FFF)]),
    ("cyrillic", &[(0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)]),
    ("armenian", &[(0x0530, 0x058F)]),
    ("hebrew", &[(0x0590, 0x05FF)]),
    (
        "arabic",
        &[
            (0x0600, 0x06FF),
            (0x0750, 0x077F),
            (0x08A0, 0x08FF),
            (0xFB50, 0xFDFF),
            (0xFE70, 0xFEFF),
        ],
    ),
    ("devanagari", &[(0x0900, 0x097F), (0xA8E0, 0xA8FF)]),
    ("bengali", &[(0x0980, 0x09FF)]),
    ("gurmukhi", &[(0x0A00, 0x0A7F)]),
    ("gujarati", &[(0x0A80, 0x0AFF)]),
    ("oriya", &[(0x0B00, 0x0B7F)]),
    ("tamil", &[(0x0B80, 0x0BFF)]),
    ("telugu", &[(0x0C00, 0x0C7F)]),
    ("kannada", &[(0x0C80, 0x0CFF)]),
    ("malayalam", &[(0x0D00, 0x0D7F)]),
    ("sinhala", &[(0x0D80, 0x0DFF)]),
    ("thai", &[(0x0E00, 0x0E7F)]),
    ("lao", &[(0x0E80, 0x0EFF)]),
    ("tibetan", &[(0x0F00, 0x0FFF)]),
    ("myanmar", &[(0x1000, 0x109F)]),
    ("georgian", &[(0x10A0, 0x10FF)]),
    ("ethiopic", &[(0x1200, 0x137F)]),
    ("khmer", &[(0x1780, 0x17FF)]),
    ("hangul", &[(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)]),
    ("kana", &[(0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF)]),
    ("han", &[(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)]),
];

const NON_EN_DIACRITIC_RATE: f64 = 0.02;
const ENGLISH_RESCUE_DIACRITIC_RATE: f64 = 0.06;
const NON_LATIN_FRACTION: f64 = 0.2;
const NON_LATIN_MIN_FRACTION: f64 = 0.1;
const NON_LATIN_MIN_LETTERS: i64 = 10;
const SHOUTED_MIN_STOPWORD: usize = 4;
const SHOUTED_MIN_WORD: usize = 5;

const NON_EN_DIACRITICS: &str = concat!(
    "àâäãáåçéèêëíìîïñóòôöõøúùûüýÿßæœ",
    "ăâîșțşţ",
    "ąćęłńśźż",
    "čďěňřšťůž",
    "őű",
    "ğı",
    "āēģīķļņūž",
    "đ",
    "ə",
    "ạảấầẩẫậắằẳẵặ",
    "ẹẻẽếềểễệỉị",
    "ọỏốồổỗộớờởỡợụủứừửữự",
    "ỳỵỷỹơư",
);

const EN_STOP: &[&str] = &[
    "after", "already", "always", "and", "any", "are", "aren", "as", "at", "be", "because", "been",
    "before", "being", "between", "both", "but", "can", "could", "couldn", "didn", "didnt", "does",
    "doesn", "doesnt", "doing", "done", "dont", "down", "during", "each", "ever", "every", "few",
    "for", "from", "has", "hasn", "have", "haven", "havent", "here", "him", "his", "how", "i",
    "if", "in", "into", "is", "isn", "isnt", "it", "ive", "many", "might", "much", "must", "never",
    "nor", "not", "of", "on", "only", "onto", "our", "please", "shall", "she", "should", "some",
    "than", "that", "thats", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "until", "very", "was", "wasn", "wasnt", "we", "were",
    "weren", "what", "whats", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "within", "without", "won", "wont", "would", "wouldn", "yet", "you", "your", "youre",
    "yours",
];

const FR_STOP: &[&str] = &[
    "alors", "au", "aux", "avec", "bien", "bonjour", "ce", "ces", "cette", "comment", "dans",
    "des", "deux", "dois", "doit", "donc", "du", "elle", "elles", "est", "et", "fait", "fois",
    "il", "ils", "je", "jour", "jours", "la", "le", "les", "ma", "mais", "merci", "mes", "mois",
    "mon", "nous", "ont", "ou", "pas", "peut", "peux", "plus", "pour", "pourquoi", "quand", "que",
    "qui", "sa", "ses", "sont", "sur", "ta", "tes", "ton", "tous", "tout", "toute", "trois",
    "très", "tu", "une", "veut", "veux", "vous", "être",
];

const DE_STOP: &[&str] = &[
    "aber", "auch", "auf", "aus", "bei", "bitte", "das", "dem", "den", "der", "dich", "die",
    "diese", "diesen", "dieser", "dieses", "dir", "ein", "eine", "einem", "einen", "einer", "für",
    "gibt", "habe", "haben", "heute", "ich", "im", "in", "ist", "jetzt", "kann", "kannst", "mein",
    "meine", "meinem", "meinen", "meiner", "mich", "mir", "mit", "nach", "nicht", "noch", "oder",
    "sich", "sind", "und", "uns", "von", "wann", "was", "welche", "werden", "wie", "wir", "wird",
    "wo", "wurde", "zu", "zum", "zur",
];

const ES_STOP: &[&str] = &[
    "ahora", "al", "algo", "alguien", "aquí", "aunque", "ayer", "buenas", "como", "con", "cual",
    "cuales", "cuando", "cuál", "cuáles", "cuándo", "cómo", "del", "desde", "despues", "después",
    "donde", "dos", "dónde", "el", "entonces", "entre", "es", "esa", "ese", "eso", "esta", "estan",
    "este", "esto", "estoy", "está", "están", "fue", "fueron", "gracias", "hace", "hacer", "hago",
    "han", "hasta", "hay", "hemos", "hola", "hoy", "la", "las", "le", "les", "lo", "los", "luego",
    "mi", "mis", "muy", "más", "nada", "nadie", "necesito", "ni", "ninguna", "nos", "nosotros",
    "nuestra", "nuestro", "otra", "para", "pero", "por", "porque", "pueda", "puede", "pueden",
    "puedes", "puedo", "pues", "que", "quien", "quienes", "quiero", "quisiera", "quién", "sabes",
    "se", "ser", "siempre", "sobre", "son", "su", "sus", "tambien", "también", "tardes", "tengo",
    "tiene", "tienen", "tienes", "todavia", "todavía", "todo", "tres", "tu", "tus", "un", "una",
    "usted", "ustedes", "y", "ya",
];

const PT_STOP: &[&str] = &[
    "agora", "ainda", "alguem", "alguém", "ali", "amanha", "amanhã", "antes", "ao", "aos", "aqui",
    "as", "até", "boa", "cadê", "com", "como", "consigo", "da", "das", "depois", "deu", "do",
    "dois", "dos", "e", "elas", "eles", "em", "entao", "então", "era", "esta", "estamos", "estao",
    "estava", "este", "estou", "está", "estão", "eu", "faco", "faz", "fazer", "faço", "ficou",
    "fiz", "foi", "gostaria", "hoje", "isso", "isto", "ja", "já", "mais", "mas", "meu", "meus",
    "minha", "minhas", "muito", "na", "nada", "nao", "nas", "nenhum", "nenhuma", "ninguem",
    "ninguém", "noite", "nos", "nossa", "nosso", "não", "nós", "o", "obrigada", "obrigado", "olá",
    "onde", "ontem", "os", "outra", "outras", "outros", "para", "pela", "pelo", "pode", "podem",
    "por", "porque", "pra", "precisa", "preciso", "quais", "qual", "quando", "que", "quem",
    "quero", "sao", "se", "ser", "seu", "sou", "sua", "são", "tambem", "também", "tarde", "tem",
    "tenho", "três", "tudo", "tá", "um", "uma", "vc", "vcs", "voce", "voces", "você", "vocês", "é",
];

const IT_STOP: &[&str] = &[
    "abbiamo", "adesso", "agli", "alla", "alle", "anche", "ancora", "avete", "che", "ci", "ciao",
    "col", "come", "con", "da", "dagli", "dal", "dalla", "dallo", "degli", "dei", "del", "della",
    "delle", "dello", "deve", "devo", "devono", "di", "dove", "e", "ed", "era", "fra", "già",
    "gli", "grazie", "ha", "hai", "hanno", "ho", "ieri", "il", "la", "le", "lo", "mai", "mi",
    "mia", "mio", "molto", "ne", "negli", "nel", "nell", "nella", "non", "o", "oggi", "per",
    "perche", "più", "poco", "qual", "quando", "questa", "questo", "scusa", "sempre", "si", "sono",
    "stata", "stato", "su", "sua", "sul", "sulla", "sulle", "tra", "tuo", "un", "una", "uno",
    "voglio", "vorrei", "è",
];

const NL_STOP: &[&str] = &[
    "aan", "dat", "deze", "door", "een", "het", "is", "maar", "met", "naar", "niet", "ook", "op",
    "te", "van", "voor", "worden", "wordt", "zijn",
];

const SV_STOP: &[&str] = &[
    "appen", "aterbetala", "aterbetalning", "att", "behover", "behöver", "blivit", "debiterade",
    "dessa", "detta", "faktura", "fel", "från", "får", "ganger", "gång", "gånger", "gör", "göra",
    "hittar", "hjalp", "hjalpa", "hjälp", "hjälpa", "här", "installningarna", "installningen",
    "inställningarna", "inställningen", "inte", "jag", "kommer", "kraschar", "kvittot",
    "losenord", "lösenord", "mig", "min", "mitt", "måste", "nar", "när", "nästa", "och", "också",
    "om", "oppnar", "paket", "ska", "skicka", "skulle", "sparningen", "spårningen", "säger",
    "till", "tva", "två", "upp", "uppdaterats", "utan", "vi", "vill", "är", "återbetala",
    "återbetalning", "öppnar",
];

const RO_STOP: &[&str] = &[
    "aceasta", "această", "acest", "acesta", "acum", "ale", "care", "dar", "din", "după", "este",
    "foarte", "fost", "fără", "lui", "mi", "nu", "pentru", "până", "sunt", "să", "trebuie",
    "vreau", "vă", "în", "și", "ți",
];

const BN_STOP: &[&str] = &[
    "abar", "ajke", "akhon", "amader", "amake", "amar", "ami", "amra", "apnake", "apnar",
    "apnara", "apni", "ar", "asbe", "bhai", "bhalo", "bolte", "bolun", "chai", "chaina",
    "dhonnobad", "dilam", "dite", "diye", "diyechi", "dorkar", "duibar", "ei", "eita", "ekbar",
    "ekhon", "ekhono", "ekta", "ferot", "geche", "gese", "hobe", "hocche", "hoise", "hoye",
    "hoyeche", "hoyni", "jabe", "jodi", "jonno", "kalke", "keno", "keu", "kharap", "khub", "ki",
    "kibhabe", "kichu", "kintu", "kivabe", "kobe", "kokhon", "korbo", "korchi", "kore", "koreche",
    "korechi", "koren", "korlam", "korsi", "korte", "korun", "kothay", "koto", "lagbe", "moddhe",
    "nai", "niye", "oi", "oita", "onek", "ota", "pabo", "paini", "parben", "parbo", "parchi",
    "parchina", "peyechi", "sathe", "shathe", "shob", "shomossa", "somossa", "tader", "tahole",
    "taka", "theke", "tomake", "tomar", "tomra", "tumi", "valo",
];

const AZ_STOP: &[&str] = &[
    "amma", "ancaq", "artiq", "artıq", "bir", "biz", "bu", "cox", "daha", "deyil", "də", "eger",
    "görə", "həm", "hər", "ile", "ilə", "isə", "kimi", "lakin", "mən", "nə", "olan", "olmasa",
    "olub", "onlar", "siz", "sonra", "sən", "ucun", "var", "ve", "və", "yalniz", "yalnız", "yox",
    "yoxdur", "çox", "üçün", "əgər",
];

const SHORT_SWEDISH_WORDS: &[&str] = &[
    "abonnemanget", "aterbetalning", "atkomst", "behover", "behöver", "betalningen", "fakturan",
    "felmeddelande", "glomt", "glömt", "inloggningen", "installningen", "inställningen", "kvitto",
    "kvittot", "losenord", "lösenord", "sparningen", "spårningen", "återbetalning", "åtkomst",
];

const NORDIC_OVERLAP_WORDS: &[&str] = &[
    "får", "hej", "ja", "jo", "kommer", "mig", "min", "nej", "om", "skulle", "tack", "vi",
];

struct StopTables {
    lists: Vec<(&'static str, HashSet<&'static str>)>,
    shared: HashSet<&'static str>,
    en_only: HashSet<&'static str>,
    collision: HashSet<&'static str>,
    nordic_overlap: HashSet<&'static str>,
    short_swedish: HashSet<&'static str>,
}

static TABLES: LazyLock<StopTables> = LazyLock::new(|| {
    let raw: [(&'static str, &'static [&'static str]); 11] = [
        ("en", EN_STOP),
        ("fr", FR_STOP),
        ("de", DE_STOP),
        ("es", ES_STOP),
        ("pt", PT_STOP),
        ("it", IT_STOP),
        ("nl", NL_STOP),
        ("sv", SV_STOP),
        ("ro", RO_STOP),
        ("bn", BN_STOP),
        ("az", AZ_STOP),
    ];
    let lists: Vec<(&'static str, HashSet<&'static str>)> = raw
        .iter()
        .map(|(code, words)| (*code, words.iter().copied().collect()))
        .collect();
    let mut membership: HashMap<&'static str, usize> = HashMap::new();
    for (_, set) in &lists {
        for word in set {
            *membership.entry(word).or_insert(0) += 1;
        }
    }
    let nordic_overlap: HashSet<&'static str> = NORDIC_OVERLAP_WORDS.iter().copied().collect();
    let mut shared: HashSet<&'static str> = membership
        .into_iter()
        .filter(|&(_, n)| n > 1)
        .map(|(w, _)| w)
        .collect();
    shared.extend(nordic_overlap.iter().copied());
    let en_only = lists[0].1.difference(&shared).copied().collect();
    let foreign: HashSet<&'static str> = lists[1..]
        .iter()
        .flat_map(|(_, set)| set.iter().copied())
        .collect();
    let collision = ["come", "son", "do", "care", "todo", "im", "per", "plus"]
        .into_iter()
        .filter(|w| foreign.contains(w))
        .collect();
    StopTables {
        lists,
        shared,
        en_only,
        collision,
        nordic_overlap,
        short_swedish: SHORT_SWEDISH_WORDS.iter().copied().collect(),
    }
});

fn stop_set(code: &str) -> Option<&'static HashSet<&'static str>> {
    TABLES
        .lists
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, set)| set)
}

fn py_is_space(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

fn is_decimal(ch: char) -> bool {
    get_general_category(ch) == GeneralCategory::DecimalNumber
}

fn is_alnum(ch: char) -> bool {
    LanguageDetection::is_alpha(ch)
        || matches!(
            get_general_category(ch),
            GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
        )
}

fn is_word_char(ch: char) -> bool {
    ch == '_' || is_alnum(ch)
}

fn is_letter_word(ch: char) -> bool {
    is_alnum(ch) && !is_decimal(ch)
}

fn is_titlecase(ch: char) -> bool {
    get_general_category(ch) == GeneralCategory::TitlecaseLetter
}

fn char_is_upper(ch: char) -> bool {
    ch.is_uppercase() && !ch.is_lowercase() && !is_titlecase(ch)
}

fn char_is_lower(ch: char) -> bool {
    ch.is_lowercase() && !ch.is_uppercase() && !is_titlecase(ch)
}

fn str_is_upper(s: &str) -> bool {
    let mut cased = false;
    for ch in s.chars() {
        if ch.is_lowercase() || is_titlecase(ch) {
            return false;
        }
        if ch.is_uppercase() {
            cased = true;
        }
    }
    cased
}

fn prefix_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn word_runs(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_letter_word(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            words.push(&text[s..idx]);
        }
    }
    if let Some(s) = start {
        words.push(&text[s..]);
    }
    words
}

fn replace_identifiers(text: &str) -> String {
    let is_ident = |c: char| is_word_char(c) || c == '-';
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < n {
        if i == 0 || !is_ident(chars[i - 1]) {
            let mut j = i;
            while j < n && is_ident(chars[j]) {
                j += 1;
            }
            let mut groups = 0;
            while j < n && (chars[j] == '.' || chars[j] == '@') {
                let mut k = j + 1;
                while k < n && is_ident(chars[k]) {
                    k += 1;
                }
                if k == j + 1 {
                    break;
                }
                j = k;
                groups += 1;
            }
            if groups > 0 {
                out.push(' ');
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn has_code_syntax(line: &str) -> bool {
    let mut prev_word = false;
    for ch in line.chars() {
        if matches!(ch, '=' | ';' | '{' | '}' | '[' | ']') || (ch == '(' && prev_word) {
            return true;
        }
        prev_word = is_word_char(ch);
    }
    false
}

fn is_joined_token(token: &str) -> bool {
    let chars: Vec<char> = token.chars().collect();
    chars
        .windows(3)
        .any(|w| is_alnum(w[0]) && matches!(w[1], '.' | '_' | '/' | '\\') && is_alnum(w[2]))
}

fn letter_runs(text: &str) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start: Option<(usize, usize)> = None;
    for (idx, ch) in text.char_indices() {
        if is_letter_word(ch) {
            start = Some(match start {
                Some((s, n)) => (s, n + 1),
                None => (idx, 1),
            });
        } else if let Some((s, n)) = start.take()
            && n >= 2
        {
            runs.push((s, idx));
        }
    }
    if let Some((s, n)) = start
        && n >= 2
    {
        runs.push((s, text.len()));
    }
    runs
}

fn blank_upper_runs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (s, e) in letter_runs(text) {
        if str_is_upper(&text[s..e]) {
            out.push_str(&text[last..s]);
            out.push(' ');
            last = e;
        }
    }
    out.push_str(&text[last..]);
    out
}

impl LanguageDetection {
    fn is_alpha(ch: char) -> bool {
        matches!(
            get_general_category(ch),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::LowercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        )
    }

    fn script_for_codepoint(cp: u32) -> Option<&'static str> {
        for (name, ranges) in SCRIPT_RANGES {
            if ranges.iter().any(|&(lo, hi)| cp >= lo && cp <= hi) {
                return Some(name);
            }
        }
        None
    }

    fn is_latin_codepoint(cp: u32) -> bool {
        cp < 0x02B0
            || (0x1E00..=0x1EFF).contains(&cp)
            || (0xFF21..=0xFF3A).contains(&cp)
            || (0xFF41..=0xFF5A).contains(&cp)
    }

    fn iter_text<'a>(state: &'a Value, depth: u32, out: &mut Vec<&'a str>) {
        if depth > 6 {
            return;
        }
        match state {
            Value::String(s) => out.push(s),
            Value::Object(map) => {
                for v in map.values() {
                    Self::iter_text(v, depth + 1, out);
                }
            }
            Value::Array(items) => {
                for v in items {
                    Self::iter_text(v, depth + 1, out);
                }
            }
            _ => {}
        }
    }

    fn leaves(state: &Value) -> Vec<&str> {
        let mut out = Vec::new();
        Self::iter_text(state, 0, &mut out);
        out
    }

    pub fn state_text(state: &Value, max_chars: usize) -> String {
        let mut parts: Vec<&str> = Vec::new();
        let mut budget = max_chars as i64;
        for leaf in Self::leaves(state) {
            if budget <= 0 {
                break;
            }
            let len = leaf.chars().count() as i64;
            if len > budget {
                parts.push(prefix_chars(leaf, budget as usize));
                break;
            }
            parts.push(leaf);
            budget -= len + 1;
        }
        prefix_chars(&parts.join(" "), max_chars).to_string()
    }

    pub fn analyse(state: &Value) -> LanguageAnalysis {
        let leaves = Self::leaves(state);
        let mut result = analyse_text(&Self::state_text(state, 4000));
        if result.script == "latin"
            && result.is_english
            && (leaves.len() > 1 || leaves.iter().any(|leaf| leaf.contains('\n')))
            && let Some((lang, mixed)) = non_english_segment(&leaves, 4000)
        {
            result.language = Some(lang.to_string());
            result.is_english = false;
            result.language_undecided = false;
            result.mixed_segment = Some(mixed);
        }
        if matches!(state, Value::String(_) | Value::Null) || !result.is_english {
            return result;
        }
        let mut best_n: i64 = -1;
        let mut best: Option<LanguageAnalysis> = None;
        for leaf in &leaves {
            let Some(det) = leaf_non_english(leaf) else {
                continue;
            };
            let n_alpha = prefix_chars(leaf, 4000)
                .chars()
                .filter(|&c| Self::is_alpha(c))
                .count() as i64;
            if n_alpha > best_n {
                best_n = n_alpha;
                best = Some(det);
            }
        }
        if let Some(best) = best {
            result.language = best.language;
            result.is_english = false;
            result.language_undecided = best.language_undecided;
        }
        result
    }
}

struct LatinProfileInner {
    language: Option<&'static str>,
    diacritic_rate: f64,
    looks_non_english: bool,
}

struct ScriptCounts {
    named: Vec<(&'static str, i64)>,
    latin: i64,
}

impl ScriptCounts {
    fn of(text: &str) -> Self {
        let mut named: Vec<(&'static str, i64)> = Vec::new();
        let mut latin = 0;
        for ch in text.chars() {
            if !LanguageDetection::is_alpha(ch) {
                continue;
            }
            let cp = ch as u32;
            if LanguageDetection::is_latin_codepoint(cp) {
                latin += 1;
                continue;
            }
            let name = LanguageDetection::script_for_codepoint(cp).unwrap_or("other");
            match named.iter_mut().find(|(n, _)| *n == name) {
                Some(entry) => entry.1 += 1,
                None => named.push((name, 1)),
            }
        }
        Self { named, latin }
    }

    fn total(&self) -> i64 {
        self.latin + self.named.iter().map(|(_, c)| c).sum::<i64>()
    }

    fn dominant(&self) -> &'static str {
        if self.total() == 0 {
            return "unknown";
        }
        let mut best: Option<(&'static str, i64)> = None;
        for &(name, count) in self
            .named
            .iter()
            .chain(std::iter::once(&("latin", self.latin)))
        {
            if best.is_none_or(|(_, b)| count > b) {
                best = Some((name, count));
            }
        }
        best.map_or("unknown", |(name, _)| name)
    }

    fn dominant_non_latin(&self) -> Option<&'static str> {
        let mut best: Option<(&'static str, i64)> = None;
        for &(name, count) in &self.named {
            if best.is_none_or(|(_, b)| count > b) {
                best = Some((name, count));
            }
        }
        best.map(|(name, _)| name)
    }
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round_ties_even() / 10000.0
}

fn non_latin_carries(non_latin: f64, n_non_latin: i64) -> bool {
    non_latin >= NON_LATIN_FRACTION
        || (non_latin >= NON_LATIN_MIN_FRACTION && n_non_latin >= NON_LATIN_MIN_LETTERS)
}

fn script_of(ch: char) -> Option<&'static str> {
    let cp = ch as u32;
    if cp < 0x0250
        || (0x1E00..=0x1EFF).contains(&cp)
        || (0xFF21..=0xFF3A).contains(&cp)
        || (0xFF41..=0xFF5A).contains(&cp)
    {
        return None;
    }
    LanguageDetection::script_for_codepoint(cp)
}

fn non_latin_words(text: &str) -> Vec<String> {
    let mut runs: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut script: Option<&'static str> = None;
    for ch in text.chars() {
        if canonical_combining_class(ch) != 0 {
            continue;
        }
        let s = script_of(ch);
        if s.is_some() && s == script {
            cur.push(ch);
            continue;
        }
        if !cur.is_empty() {
            runs.push(std::mem::take(&mut cur));
        }
        if s.is_some() {
            cur.push(ch);
        }
        script = s;
    }
    if !cur.is_empty() {
        runs.push(cur);
    }
    runs.into_iter()
        .filter(|w| w.chars().count() >= 2 && !w.chars().next().is_some_and(char_is_upper))
        .collect()
}

fn english_rescued_by_words(word_set: &HashSet<&str>, diac_rate: f64) -> bool {
    if diac_rate >= ENGLISH_RESCUE_DIACRITIC_RATE {
        return false;
    }
    if word_set.intersection(&TABLES.en_only).count() < 2 {
        return false;
    }
    word_set
        .iter()
        .filter(|w| w.chars().any(|c| NON_EN_DIACRITICS.contains(c)))
        .count()
        <= 1
}

fn latin_profile_inner(text: &str) -> LatinProfileInner {
    let cleaned = replace_identifiers(text).replace('İ', "i").to_lowercase();
    let words = word_runs(&cleaned);
    let lowered = text.to_lowercase();
    let diac = lowered
        .chars()
        .filter(|c| NON_EN_DIACRITICS.contains(*c))
        .count();
    let diac_rate = diac as f64 / (lowered.chars().count().max(1) as f64);
    let non_english = diac_rate >= NON_EN_DIACRITIC_RATE;
    let word_set: HashSet<&str> = words.iter().copied().collect();
    let tables = &*TABLES;
    let nordic_overlap =
        !word_set.is_disjoint(&tables.nordic_overlap) && word_set.is_disjoint(&tables.en_only);
    if words.len() > 1 && words.len() < 4 && !word_set.is_disjoint(&tables.short_swedish) {
        return LatinProfileInner {
            language: Some("sv"),
            diacritic_rate: diac_rate,
            looks_non_english: non_english,
        };
    }
    if words.len() < 4 {
        return LatinProfileInner {
            language: None,
            diacritic_rate: diac_rate,
            looks_non_english: non_english || nordic_overlap,
        };
    }

    let mut counts: HashMap<&str, i64> = HashMap::new();
    for w in &words {
        *counts.entry(w).or_insert(0) += 1;
    }
    let score_of = |set: &HashSet<&'static str>| -> i64 {
        counts
            .iter()
            .filter(|(w, _)| set.contains(*w))
            .map(|(w, n)| if tables.collision.contains(w) { 1 } else { *n })
            .sum()
    };
    let en = score_of(&tables.lists[0].1);

    let mut best_lg: Option<&'static str> = None;
    let mut best: i64 = 0;
    for (code, set) in tables.lists.iter().skip(1) {
        if !word_set
            .iter()
            .any(|w| set.contains(w) && !tables.shared.contains(w))
        {
            continue;
        }
        let score = score_of(set);
        if best_lg.is_none() || score > best {
            best_lg = Some(code);
            best = score;
        }
    }

    let mut language: Option<&'static str> = None;
    if best_lg.is_some() && best >= 2i64.max(en + 2) {
        language = best_lg;
    } else if best_lg == Some("sv")
        && word_set.contains("inte")
        && word_set.contains("kan")
        && matches!(words[0], "kan" | "jag" | "vi")
        && en <= 1
    {
        language = best_lg;
    } else if best_lg.is_some() && non_english && best >= 2i64.max(en) {
        language = best_lg;
    } else if en > 0 && (!non_english || english_rescued_by_words(&word_set, diac_rate)) {
        language = Some("en");
    }
    LatinProfileInner {
        language,
        diacritic_rate: diac_rate,
        looks_non_english: non_english || (language.is_none() && nordic_overlap),
    }
}

fn shouted(text: &str) -> bool {
    text.chars().any(char_is_upper) && !text.chars().any(char_is_lower)
}

fn shouted_evidence(tokens: &[&str], lang: &str, diacritic_rate: f64) -> bool {
    if !tokens.iter().any(|t| t.chars().count() >= SHOUTED_MIN_WORD) {
        return false;
    }
    if diacritic_rate >= NON_EN_DIACRITIC_RATE {
        return true;
    }
    let Some(stop) = stop_set(lang) else {
        return false;
    };
    tokens
        .iter()
        .map(|t| t.to_lowercase())
        .any(|w| stop.contains(w.as_str()) && w.chars().count() >= SHOUTED_MIN_STOPWORD)
}

fn named_prose_language(segment: &str) -> Option<&'static str> {
    if py_strip(segment).is_empty() || has_code_syntax(segment) {
        return None;
    }
    let mut prose = segment
        .split(py_is_space)
        .filter(|tok| !tok.is_empty() && !is_joined_token(tok))
        .collect::<Vec<_>>()
        .join(" ");
    let is_shouted = shouted(&prose);
    if !is_shouted {
        prose = blank_upper_runs(&prose);
    }
    let tokens = word_runs(&prose);
    if tokens.len() < 4 {
        return None;
    }
    let prof = latin_profile_inner(&prose);
    let lang = prof.language?;
    if lang == "en" {
        return None;
    }
    if is_shouted && !shouted_evidence(&tokens, lang, prof.diacritic_rate) {
        return None;
    }
    let stop = stop_set(lang)?;
    let distinct: HashSet<String> = tokens.iter().map(|t| t.to_lowercase()).collect();
    if distinct
        .iter()
        .filter(|w| stop.contains(w.as_str()))
        .count()
        < 2
    {
        return None;
    }
    Some(lang)
}

fn non_english_segment(leaves: &[&str], max_chars: usize) -> Option<(&'static str, String)> {
    let mut seen = 0usize;
    for leaf in leaves {
        for seg in leaf.split('\n') {
            if seen >= max_chars {
                return None;
            }
            let seg = prefix_chars(seg, max_chars - seen);
            seen += seg.chars().count();
            if let Some(lang) = named_prose_language(seg) {
                return Some((lang, py_strip(seg).to_string()));
            }
        }
    }
    None
}

fn analyse_text(text: &str) -> LanguageAnalysis {
    let counts = ScriptCounts::of(text);
    let total = counts.total();
    let mut script = counts.dominant();
    let non_latin = if total > 0 {
        round4(1.0 - counts.latin as f64 / total as f64)
    } else {
        0.0
    };
    let n_non_latin = (non_latin * total as f64).round_ties_even() as i64;
    if script == "latin"
        && !non_latin_words(text).is_empty()
        && non_latin_carries(non_latin, n_non_latin)
        && let Some(promoted) = counts.dominant_non_latin()
    {
        script = promoted;
    }
    if script == "unknown" {
        return LanguageAnalysis {
            script: "unknown".to_string(),
            language: None,
            is_english: true,
            language_undecided: true,
            diacritic_rate: 0.0,
            non_latin_fraction: 0.0,
            mixed_segment: None,
        };
    }
    if script != "latin" {
        return LanguageAnalysis {
            script: script.to_string(),
            language: None,
            is_english: false,
            language_undecided: true,
            diacritic_rate: 0.0,
            non_latin_fraction: non_latin,
            mixed_segment: None,
        };
    }
    let prof_lat = latin_profile_inner(text);
    let mut lang = prof_lat.language;
    if let Some(named) = lang
        && named != "en"
        && !non_latin_carries(non_latin, n_non_latin)
    {
        if shouted(text) {
            if !shouted_evidence(&word_runs(text), named, prof_lat.diacritic_rate) {
                lang = None;
            }
        } else {
            let caps: Vec<&str> = letter_runs(text)
                .into_iter()
                .map(|(s, e)| &text[s..e])
                .filter(|run| str_is_upper(run))
                .collect();
            if !caps.is_empty() && !caps.iter().any(|c| c.chars().count() >= SHOUTED_MIN_WORD) {
                let blanked = blank_upper_runs(text);
                if blanked != text {
                    lang = latin_profile_inner(&blanked).language;
                }
            }
        }
    }
    let undecided = lang.is_none();
    let english = lang == Some("en") || (undecided && !prof_lat.looks_non_english);
    LanguageAnalysis {
        script: "latin".to_string(),
        language: lang.map(str::to_string),
        is_english: english,
        language_undecided: undecided,
        diacritic_rate: round4(prof_lat.diacritic_rate),
        non_latin_fraction: non_latin,
        mixed_segment: None,
    }
}

fn leaf_non_english(leaf: &str) -> Option<LanguageAnalysis> {
    let mut best_n: i64 = -1;
    let mut best: Option<LanguageAnalysis> = None;
    for line in leaf.split('\n') {
        if line.chars().count() < 7 {
            continue;
        }
        let sample = prefix_chars(line, 4000);
        if py_strip(sample).is_empty() || has_code_syntax(sample) {
            continue;
        }
        let det = analyse_text(sample);
        if det.is_english {
            continue;
        }
        let named = det.language.as_deref().is_some_and(|l| l != "en")
            && named_prose_language(sample).is_some();
        let n_alpha = sample
            .chars()
            .filter(|&c| LanguageDetection::is_alpha(c))
            .count() as i64;
        if !named {
            if det.script != "latin" && det.script != "unknown" {
                if non_latin_words(sample).is_empty() || n_alpha < NON_LATIN_MIN_LETTERS {
                    continue;
                }
            } else if !(det.diacritic_rate >= NON_EN_DIACRITIC_RATE && word_runs(sample).len() >= 4)
            {
                continue;
            }
        }
        if n_alpha > best_n {
            best_n = n_alpha;
            best = Some(det);
        }
    }
    best
}
