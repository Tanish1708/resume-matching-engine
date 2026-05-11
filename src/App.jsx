import { useState, useMemo } from "react";

// ╔══════════════════════════════════════════════════════════════════╗
// ║  RESUME MATCHING ENGINE — Redrob AI Campus Hackathon            ║
// ║  Pipeline: Normalize → Dedupe → Vocab → TF-IDF → Cosine Rank   ║
// ╚══════════════════════════════════════════════════════════════════╝

// ── SKILL ALIAS MAP (exact as provided, no modifications) ─────────
const SKILL_ALIASES = {
  "python":"python","pyhton":"python",
  "java":"java",
  "javascript":"javascript","javascrpit":"javascript","js":"javascript",
  "typescript":"typescript","typescrpit":"typescript",
  "c++":"cpp","cpp":"cpp",
  "r":"r","kotlin":"kotlin",
  "machinelearning":"machine_learning","machine learning":"machine_learning",
  "ml":"machine_learning","sklearn":"machine_learning",
  "deeplearning":"deep_learning","deep learning":"deep_learning","deep-learning":"deep_learning",
  "tensorflow":"tensorflow","pytorch":"pytorch","keras":"keras",
  "nlp":"nlp","bert":"bert","xgboost":"xgboost",
  "feature engineering":"feature_engineering",
  "statistics":"statistics","stats":"statistics",
  "regression":"regression","clustering":"clustering",
  "data-viz":"data_visualization","data visualization":"data_visualization",
  "data viz":"data_visualization","matplotlib":"data_visualization",
  "tableau":"data_visualization","power-bi":"data_visualization",
  "power bi":"data_visualization","powerbi":"data_visualization",
  "pandas":"pandas","numpy":"numpy",
  "react":"react","reacts":"react","reactjs":"react",
  "vue":"vue","vue.js":"vue","vuejs":"vue",
  "redux":"redux","tailwind":"tailwind",
  "html/css":"html_css","html css":"html_css","html":"html_css","css":"html_css",
  "jest":"jest","graphql":"graphql",
  "node.js":"nodejs","nodejs":"nodejs","node js":"nodejs",
  "flask":"flask",
  "spring boot":"spring_boot","springboot":"spring_boot",
  "rest api":"rest_api","rest":"rest_api","restapi":"rest_api",
  "microservices":"microservices",
  "sql":"sql","mysql":"mysql","mysq":"mysql",
  "postgresql":"postgresql","postgres":"postgresql",
  "mongodb":"mongodb","redis":"redis",
  "docker":"docker",
  "kubernetes":"kubernetes","kubernates":"kubernetes","k8s":"kubernetes",
  "ci/cd":"ci_cd","cicd":"ci_cd","ci cd":"ci_cd",
  "aws":"aws",
  "android":"android","firebase":"firebase",
  "algorithms":"algorithms","algoritms":"algorithms",
  "data structure":"data_structures","data structures":"data_structures",
  "competitive programming":"competitive_programming",
  "ui/ux":"ui_ux","ui ux":"ui_ux","figma":"figma",
};

// ── DATASET ───────────────────────────────────────────────────────
const RESUMES_RAW = [
  { id:"01", name:"Arjun Sharma",    bg:"TCS Intern · BITS Pilani CSE 2024",        skills:"Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning" },
  { id:"02", name:"Priya Nair",      bg:"Freelance Web Developer · VIT IT 2024",    skills:"JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS" },
  { id:"03", name:"Rahul Gupta",     bg:"Infosys SDE Intern · IIT Delhi 2023",      skills:"Java, Spring Boot, MySql, Microservices, Docker, kubernates" },
  { id:"04", name:"Sneha Patel",     bg:"IISc Research Assistant · IIIT Hyd 2024",  skills:"Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib" },
  { id:"05", name:"Vikram Singh",    bg:"Google SWE Intern · IIT Bombay 2024",      skills:"C++, Algoritms, Data Structure, competitive programming, python" },
  { id:"06", name:"Ananya Krishnan", bg:"Full Stack Developer · NIT Trichy 2022",   skills:"javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD" },
  { id:"07", name:"Karan Mehta",     bg:"Data Analyst · Delhi University 2023",     skills:"Python, Sklearn, XGboost, feature engineering, SQL, tableau" },
  { id:"08", name:"Deepika Rao",     bg:"Samsung Android Intern · NSIT 2024",       skills:"Java, Android, Kotlin, Firebase, REST, UI/UX, figma" },
  { id:"09", name:"Aditya Kumar",    bg:"Frontend SDE · Flipkart / IIIT Bangalore", skills:"Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest" },
  { id:"10", name:"Meera Iyer",      bg:"Data Science Intern · Wipro 2024",         skills:"python, R, statistics, ML, regression, clustering, Power-BI" },
];

const JDS_RAW = [
  { id:"JD1", company:"Kakao", location:"Seoul",     role:"ML Engineer",
    required:"Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
    preferred:"NLP, BERT, Feature Engineering, Statistics" },
  { id:"JD2", company:"Naver", location:"Seongnam", role:"Backend Engineer",
    required:"Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
    preferred:"REST API, CI/CD, Redis" },
  { id:"JD3", company:"Line",  location:"Seoul",     role:"Frontend Engineer",
    required:"JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
    preferred:"Node.js, GraphQL, Redux, Jest, AWS" },
];

// ══════════════════════════════════════════════════════════════════
//  PIPELINE
// ══════════════════════════════════════════════════════════════════

// Pre-compute multi-word phrases sorted longest-first.
// Longest-first ensures "competitive programming" is tried before
// any shorter phrase could interfere with a partial token.
const MULTI_WORD_PHRASES = Object.keys(SKILL_ALIASES)
  .filter(k => k.includes(" "))
  .sort((a, b) => b.length - a.length);

// ── STEP 1 & 2: Normalize + Deduplicate ──────────────────────────
// Returns sorted canonical skill array + list of discarded tokens.
// Uses strict === equality — never substring/includes — to prevent
// false partial matches (e.g. "postgresql" containing "sql").
function normalizeSkills(rawSkills) {
  const tokens = rawSkills.toLowerCase().split(",").map(t => t.trim());
  const seen = new Set();
  const discarded = [];

  for (const token of tokens) {
    if (!token) continue; // guard against trailing commas

    let canonical = null;

    // Priority 1: exact match against multi-word phrases (longest first)
    for (const phrase of MULTI_WORD_PHRASES) {
      if (token === phrase) { canonical = SKILL_ALIASES[phrase]; break; }
    }

    // Priority 2: exact single-token alias lookup
    if (canonical === null) {
      canonical = SKILL_ALIASES[token] ?? null;
    }

    if (canonical !== null) {
      seen.add(canonical); // Set handles deduplication automatically
    } else {
      discarded.push(token); // tokens not in alias map are discarded per spec
    }
  }

  return { skills: [...seen].sort(), discarded };
}

// ── STEP 3: Shared Vocabulary ─────────────────────────────────────
// Union of all normalized resume skills, sorted alphabetically.
function buildVocabulary(resumes) {
  const vocab = new Set();
  resumes.forEach(r => r.normalizedSkills.forEach(s => vocab.add(s)));
  return [...vocab].sort();
}

// ── STEP 4: TF-IDF ────────────────────────────────────────────────
// TF  = 1 / N   (post-dedup every skill appears exactly once, so count=1)
// IDF = ln(10 / df(skill))   natural log, no smoothing, corpus size = 10
// TF-IDF = TF × IDF
function computeTFIDF(resumes, vocab) {
  // Document frequency per skill across the 10-resume corpus
  const df = {};
  for (const skill of vocab) {
    df[skill] = resumes.filter(r => r.normalizedSkills.includes(skill)).length;
  }

  return resumes.map(resume => {
    const N = resume.normalizedSkills.length;
    const tfidfMap = {}; // { skill: { tf, idf, val } } — used by debug panel
    const vector = vocab.map(skill => {
      if (!resume.normalizedSkills.includes(skill)) return 0;
      const tf  = 1 / N;
      const idf = Math.log(10 / df[skill]);
      const val = tf * idf;
      tfidfMap[skill] = { tf, idf, val };
      return val;
    });
    return { ...resume, tfidfVector: vector, tfidfMap, df };
  });
}

// ── STEP 5: JD Binary Vectors ─────────────────────────────────────
// 1 if skill is in JD's normalized skill set, 0 otherwise.
function buildJDVector(jdSkills, vocab) {
  return vocab.map(skill => jdSkills.includes(skill) ? 1 : 0);
}

// ── STEP 6: Cosine Similarity ─────────────────────────────────────
// Cosine(A, B) = (A · B) / (|A| × |B|)
// A = resume TF-IDF vector, B = JD binary vector, |A| = Euclidean norm
function cosineSimilarity(A, B) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < A.length; i++) {
    dot   += A[i] * B[i];
    normA += A[i] * A[i];
    normB += B[i] * B[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

// ── ORCHESTRATOR ──────────────────────────────────────────────────
function runEngine() {
  // Steps 1+2: normalize and deduplicate all resumes
  const resumes = RESUMES_RAW.map(r => {
    const { skills, discarded } = normalizeSkills(r.skills);
    return { ...r, normalizedSkills: skills, discardedTokens: discarded };
  });

  // Step 3: build shared vocabulary
  const vocab = buildVocabulary(resumes);

  // Step 4: TF-IDF vectors for resumes
  const resumesWithTFIDF = computeTFIDF(resumes, vocab);

  // Step 5: normalize JD skills + build binary vectors
  const jds = JDS_RAW.map(jd => {
    const { skills: jdSkills, discarded: jdDiscarded } =
      normalizeSkills(jd.required + ", " + jd.preferred);
    const vector = buildJDVector(jdSkills, vocab);
    return { ...jd, normalizedSkills: jdSkills, jdDiscarded, vector };
  });

  // Step 6: cosine similarity + rank; tie-break alphabetically by name
  const results = jds.map(jd => {
    const rankings = resumesWithTFIDF.map(r => {
      const score = cosineSimilarity(r.tfidfVector, jd.vector);
      const matchedSkills = r.normalizedSkills.filter(s =>  jd.normalizedSkills.includes(s));
      const missedSkills  = jd.normalizedSkills.filter(s => !r.normalizedSkills.includes(s));
      return { name: r.name, id: r.id, bg: r.bg, score,
               matchedSkills, missedSkills, allSkills: r.normalizedSkills,
               tfidfMap: r.tfidfMap };
    });
    rankings.sort((a, b) =>
      Math.abs(b.score - a.score) > 1e-9
        ? b.score - a.score
        : a.name.localeCompare(b.name)
    );
    return { ...jd, rankings };
  });

  return { resumes: resumesWithTFIDF, vocab, jds, results };
}

// ══════════════════════════════════════════════════════════════════
//  UI CONSTANTS & MICRO-COMPONENTS
// ══════════════════════════════════════════════════════════════════

const JD_THEME = {
  JD1: { accent: "#fb923c", label: "ML" },
  JD2: { accent: "#60a5fa", label: "BE" },
  JD3: { accent: "#34d399", label: "FE" },
};
const MEDAL = ["🥇", "🥈", "🥉"];
const TABS = [
  { id: "results",  icon: "◈", label: "Rankings"   },
  { id: "pipeline", icon: "⌬", label: "Pipeline"   },
  { id: "tfidf",   icon: "∑", label: "TF-IDF"     },
  { id: "vocab",   icon: "≡", label: "Vocabulary" },
];

function SkillChip({ label, variant = "default", dim = false }) {
  const palette = {
    default: { bg:"#1c1c2e", border:"#2e2e4a", color:"#a5b4fc" },
    match:   { bg:"#052e16", border:"#166534", color:"#4ade80" },
    miss:    { bg:"#2d1515", border:"#7f1d1d", color:"#fca5a5" },
  };
  const c = palette[variant] || palette.default;
  return (
    <span style={{
      background:c.bg, border:`1px solid ${c.border}`, color:c.color,
      fontSize:10, padding:"2px 8px", borderRadius:4,
      fontFamily:"monospace", opacity: dim ? 0.4 : 1, display:"inline-block",
    }}>{label}</span>
  );
}

function ScoreBar({ score, accent, max }) {
  return (
    <div style={{ height:3, background:"#1e1e2e", borderRadius:2, overflow:"hidden" }}>
      <div style={{
        height:"100%", borderRadius:2,
        width:`${Math.min((score/max)*100,100)}%`,
        background:`linear-gradient(90deg, ${accent}66, ${accent})`,
      }} />
    </div>
  );
}

function Card({ children, style={} }) {
  return (
    <div style={{ background:"#13131e", border:"1px solid #1e1e2e", borderRadius:10, overflow:"hidden", ...style }}>
      {children}
    </div>
  );
}

function SectionLabel({ children }) {
  return (
    <div style={{ fontSize:9, letterSpacing:3, color:"#3a3a5a", textTransform:"uppercase",
                  marginBottom:16, fontFamily:"monospace" }}>
      {children}
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════
//  TAB: RESULTS
// ══════════════════════════════════════════════════════════════════

function ResultsTab({ results }) {
  const [detail, setDetail] = useState(null); // { jdId, rank }

  const maxScore = useMemo(() => {
    let m = 0;
    results.forEach(jd => jd.rankings.forEach(r => { if (r.score > m) m = r.score; }));
    return m || 1;
  }, [results]);

  // Build unified cross-JD score table
  const crossTable = useMemo(() => {
    const map = {};
    results.forEach(jd => {
      jd.rankings.forEach((c, i) => {
        if (!map[c.name]) map[c.name] = { name: c.name, scores: {} };
        map[c.name].scores[jd.id] = { score: c.score, rank: i + 1 };
      });
    });
    return Object.values(map).sort((a, b) => {
      const sa = Object.values(a.scores).reduce((s,v)=>s+v.score,0);
      const sb = Object.values(b.scores).reduce((s,v)=>s+v.score,0);
      return sb - sa;
    });
  }, [results]);

  return (
    <div>
      <SectionLabel>Top 3 Candidates · Ranked by Cosine Similarity</SectionLabel>

      {results.map(jd => {
        const th = JD_THEME[jd.id];
        const top3 = jd.rankings.slice(0, 3);
        return (
          <Card key={jd.id} style={{ marginBottom:18 }}>
            {/* JD header */}
            <div style={{
              padding:"14px 18px", borderBottom:"1px solid #1a1a2e",
              display:"flex", alignItems:"center", gap:12,
              background:"linear-gradient(90deg,#14142a,#13131e)",
            }}>
              <span style={{
                background:th.accent, color:"#000", fontSize:9,
                fontWeight:800, padding:"3px 8px", borderRadius:3,
                fontFamily:"monospace", letterSpacing:1,
              }}>{th.label}</span>
              <div style={{ flex:1 }}>
                <div style={{ color:"#e2e2f0", fontWeight:700, fontSize:13 }}>
                  {jd.company}
                  <span style={{ color:"#3a3a5e", fontWeight:400, fontSize:11 }}> · {jd.location}</span>
                </div>
                <div style={{ color:"#4a4a6a", fontSize:10, marginTop:1 }}>{jd.role}</div>
              </div>
              <div style={{ textAlign:"right" }}>
                <div style={{ fontSize:9, color:"#3a3a5e", fontFamily:"monospace" }}>VOCAB COVERAGE</div>
                <div style={{ fontSize:11, color:th.accent, fontFamily:"monospace", marginTop:2 }}>
                  {jd.normalizedSkills.length} skills matched
                  {jd.jdDiscarded?.length > 0 &&
                    <span style={{ color:"#3a3a5e" }}> · {jd.jdDiscarded.length} discarded</span>}
                </div>
              </div>
            </div>

            {/* Top-3 rows */}
            {top3.map((c, i) => {
              const isOpen = detail?.jdId === jd.id && detail?.rank === i;
              return (
                <div key={c.name}>
                  <div
                    onClick={() => setDetail(isOpen ? null : { jdId:jd.id, rank:i })}
                    style={{
                      padding:"13px 18px", display:"flex", alignItems:"center", gap:13,
                      cursor:"pointer", borderBottom: i < 2 || isOpen ? "1px solid #1a1a2e" : "none",
                      background: isOpen ? "#14142a" : "transparent",
                    }}
                  >
                    <span style={{ fontSize:18, width:26, flexShrink:0 }}>{MEDAL[i]}</span>
                    <div style={{ flex:1, minWidth:0 }}>
                      <div style={{ fontWeight:700, color:"#e2e2f0", fontSize:13 }}>{c.name}</div>
                      <div style={{ color:"#2e2e4a", fontSize:9, marginTop:1 }}>{c.bg}</div>
                      <div style={{ marginTop:6 }}>
                        <ScoreBar score={c.score} accent={th.accent} max={maxScore} />
                      </div>
                    </div>
                    <div style={{ textAlign:"right", flexShrink:0 }}>
                      <div style={{ fontSize:19, fontWeight:700, color:th.accent,
                                    fontFamily:"monospace", lineHeight:1 }}>
                        {c.score.toFixed(4)}
                      </div>
                      <div style={{ fontSize:9, color:"#3a3a5e", marginTop:2 }}>
                        {c.matchedSkills.length}/{jd.normalizedSkills.length} skills
                      </div>
                    </div>
                    <span style={{ color:"#2e2e4e", fontSize:10 }}>{isOpen?"▲":"▼"}</span>
                  </div>

                  {/* Expanded skill breakdown */}
                  {isOpen && (
                    <div style={{ padding:"12px 18px 14px 58px", background:"#0f0f18",
                                  borderBottom:"1px solid #1a1a2e" }}>
                      <div style={{ fontSize:9, color:"#3a3a5e", fontFamily:"monospace", marginBottom:8 }}>
                        SKILL BREAKDOWN
                      </div>
                      <div style={{ display:"flex", flexWrap:"wrap", gap:5 }}>
                        {c.matchedSkills.map(s => <SkillChip key={s} label={"✓ "+s} variant="match" />)}
                        {c.missedSkills.map(s  => <SkillChip key={s} label={"✗ "+s} variant="miss"  />)}
                        {c.allSkills.filter(s => !jd.normalizedSkills.includes(s)).map(s =>
                          <SkillChip key={s} label={s} dim />
                        )}
                      </div>
                      <div style={{ fontSize:9, color:"#3a3a5e", marginTop:10 }}>
                        <span style={{ color:"#4ade80" }}>■</span> matched &nbsp;
                        <span style={{ color:"#f87171" }}>■</span> JD skill missing &nbsp;
                        <span style={{ color:"#2e2e4e" }}>■</span> unrelated
                      </div>
                    </div>
                  )}
                </div>
              );
            })}

            {/* Submission-format answer block */}
            <div style={{ background:"#0a0a11", borderTop:"1px solid #1a1a2e",
                          padding:"10px 18px", fontFamily:"monospace", fontSize:11 }}>
              <span style={{ color:"#2a2a40" }}>// submission answer</span><br/>
              <span style={{ color:th.accent }}>{jd.id}</span>
              <span style={{ color:"#4a4a6a" }}> — {jd.company} ({jd.role})</span><br/>
              {top3.map(c => (
                <span key={c.name}>
                  <span style={{ color:"#e2e2f0" }}>{c.name}</span>
                  <span style={{ color:th.accent }}>({c.score.toFixed(2)})</span>
                  <span style={{ color:"#3a3a5e" }}>, </span>
                </span>
              ))}
            </div>
          </Card>
        );
      })}

      {/* Full cross-JD ranking table */}
      <SectionLabel style={{ marginTop:28 }}>Full Rankings — All 10 Candidates × 3 JDs</SectionLabel>
      <div style={{ overflowX:"auto" }}>
        <table style={{ width:"100%", borderCollapse:"collapse", fontSize:11, fontFamily:"monospace" }}>
          <thead>
            <tr style={{ borderBottom:"1px solid #1e1e2e" }}>
              <th style={{ textAlign:"left",  padding:"8px 12px", color:"#3a3a5e", fontWeight:600 }}>#</th>
              <th style={{ textAlign:"left",  padding:"8px 12px", color:"#3a3a5e", fontWeight:600 }}>Candidate</th>
              {results.map(jd => (
                <th key={jd.id} style={{ textAlign:"right", padding:"8px 12px",
                                         color:JD_THEME[jd.id].accent, fontWeight:600 }}>
                  {jd.id}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {crossTable.map((c, idx) => (
              <tr key={c.name} style={{
                borderBottom:"1px solid #13131e",
                background: idx % 2 === 0 ? "#0f0f18" : "transparent",
              }}>
                <td style={{ padding:"7px 12px", color:"#2e2e4e" }}>{idx+1}</td>
                <td style={{ padding:"7px 12px", color:"#c4c4e0" }}>{c.name}</td>
                {results.map(jd => {
                  const e = c.scores[jd.id];
                  const isTop = e.rank <= 3;
                  return (
                    <td key={jd.id} style={{
                      padding:"7px 12px", textAlign:"right",
                      color: isTop ? JD_THEME[jd.id].accent : "#2e2e4e",
                      fontWeight: isTop ? 700 : 400,
                    }}>
                      {e.score.toFixed(4)}
                      {isTop && <sup style={{ fontSize:8, marginLeft:2 }}>#{e.rank}</sup>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════
//  TAB: PIPELINE
// ══════════════════════════════════════════════════════════════════

function PipelineTab({ resumes }) {
  const [expanded, setExpanded] = useState(null);

  const STAGES = [
    { key:"raw",        label:"① Raw Input",        color:"#ef4444" },
    { key:"tokens",     label:"② Lowercase + Split", color:"#f97316" },
    { key:"normalized", label:"③ Alias Mapped",      color:"#eab308" },
    { key:"deduped",    label:"④ Canonical Output",  color:"#22c55e" },
  ];

  return (
    <div>
      <SectionLabel>Normalization Pipeline — Token-Level Trace Per Candidate</SectionLabel>
      <p style={{ color:"#3a3a5e", fontSize:10, fontFamily:"monospace", marginBottom:18 }}>
        Click any candidate to trace every token through the 4-stage normalization pipeline.
        Discarded tokens (absent from SKILL_ALIASES) are highlighted.
      </p>

      {resumes.map(r => {
        const isOpen = expanded === r.id;
        const rawTokens = r.skills.toLowerCase().split(",").map(t => t.trim());
        return (
          <Card key={r.id} style={{ marginBottom:6 }}>
            <div
              onClick={() => setExpanded(isOpen ? null : r.id)}
              style={{ padding:"11px 16px", cursor:"pointer",
                       display:"flex", alignItems:"center", gap:10 }}
            >
              <span style={{ fontFamily:"monospace", fontSize:9, color:"#6366f1",
                             background:"#1c1c3a", padding:"2px 7px", borderRadius:3 }}>
                {r.id}
              </span>
              <span style={{ color:"#e2e2f0", fontWeight:600, fontSize:12 }}>{r.name}</span>
              <span style={{ color:"#3a3a5e", fontSize:10, marginLeft:"auto" }}>
                {rawTokens.length} raw → {r.normalizedSkills.length} canonical
                {r.discardedTokens.length > 0 &&
                  <span style={{ color:"#ef4444", marginLeft:8 }}>
                    {r.discardedTokens.length} discarded
                  </span>}
                <span style={{ marginLeft:8 }}>{isOpen?"▲":"▼"}</span>
              </span>
            </div>

            {isOpen && (
              <div style={{ padding:"0 16px 16px", borderTop:"1px solid #1a1a2e" }}>
                {STAGES.map(stage => {
                  let items = [];
                  if (stage.key === "raw") {
                    items = [r.skills];
                  } else if (stage.key === "tokens") {
                    items = rawTokens;
                  } else if (stage.key === "normalized") {
                    items = rawTokens.map(tok => {
                      for (const phrase of MULTI_WORD_PHRASES) {
                        if (tok === phrase) return `${tok} → ${SKILL_ALIASES[phrase]}`;
                      }
                      return SKILL_ALIASES[tok]
                        ? `${tok} → ${SKILL_ALIASES[tok]}`
                        : `${tok} → ✗`;
                    });
                  } else {
                    items = r.normalizedSkills;
                  }

                  return (
                    <div key={stage.key} style={{ marginTop:12 }}>
                      <div style={{ fontSize:9, color:stage.color, fontFamily:"monospace", marginBottom:5 }}>
                        {stage.label}
                      </div>
                      <div style={{ display:"flex", flexWrap:"wrap", gap:4 }}>
                        {items.map((item, i) => {
                          const bad = stage.key === "normalized" && item.endsWith("→ ✗");
                          return (
                            <span key={i} style={{
                              fontFamily:"monospace", fontSize:10,
                              background: bad ? "#2d1515" : "#1c1c2e",
                              border:`1px solid ${bad ? "#7f1d1d" : "#2e2e4a"}`,
                              color: bad ? "#f87171" : "#c4c4e0",
                              padding:"2px 8px", borderRadius:4,
                            }}>{item}</span>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}

                {r.discardedTokens.length > 0 && (
                  <div style={{ marginTop:12, padding:"8px 12px",
                                background:"#1a0e0e", border:"1px solid #3f1515",
                                borderRadius:6, fontFamily:"monospace", fontSize:10, color:"#f87171" }}>
                    ⚠ Discarded (not in SKILL_ALIASES): {r.discardedTokens.join(", ")}
                  </div>
                )}
              </div>
            )}
          </Card>
        );
      })}
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════
//  TAB: TF-IDF
// ══════════════════════════════════════════════════════════════════

function TFIDFTab({ resumes, vocab }) {
  const [selectedId, setSelectedId] = useState(resumes[0].id);
  const resume = resumes.find(r => r.id === selectedId);
  const N = resume.normalizedSkills.length;
  const activeSkills = vocab.filter(s => resume.normalizedSkills.includes(s));

  return (
    <div>
      <SectionLabel>TF-IDF Computation — Per Resume Breakdown</SectionLabel>

      {/* Selector */}
      <div style={{ display:"flex", flexWrap:"wrap", gap:5, marginBottom:18 }}>
        {resumes.map(r => (
          <button key={r.id} onClick={() => setSelectedId(r.id)} style={{
            padding:"5px 11px", borderRadius:5, cursor:"pointer",
            fontFamily:"monospace", fontSize:10,
            background: selectedId === r.id ? "#6366f1" : "#16161f",
            border:`1px solid ${selectedId === r.id ? "#6366f1" : "#1e1e2e"}`,
            color: selectedId === r.id ? "#fff" : "#4a4a6a",
          }}>
            {r.id} {r.name.split(" ")[0]}
          </button>
        ))}
      </div>

      <Card>
        {/* Summary row */}
        <div style={{ padding:"12px 16px", borderBottom:"1px solid #1a1a2e",
                      display:"flex", gap:24, flexWrap:"wrap",
                      background:"linear-gradient(90deg,#14142a,#13131e)" }}>
          {[
            { label:"Candidate", value:resume.name, color:"#e2e2f0" },
            { label:"N (unique skills)", value:N, color:"#6366f1" },
            { label:"TF per skill", value:`1/${N} = ${(1/N).toFixed(6)}`, color:"#6366f1" },
          ].map(s => (
            <div key={s.label}>
              <div style={{ fontSize:9, color:"#3a3a5e", fontFamily:"monospace" }}>{s.label}</div>
              <div style={{ color:s.color, fontWeight:700, fontSize:12,
                            fontFamily:"monospace", marginTop:2 }}>{s.value}</div>
            </div>
          ))}
        </div>

        {/* Formula annotation */}
        <div style={{ padding:"8px 16px", borderBottom:"1px solid #1a1a2e",
                      fontFamily:"monospace", fontSize:10, color:"#3a3a5e",
                      background:"#0f0f18" }}>
          TF = 1/N &nbsp;·&nbsp; IDF = ln(10/df) &nbsp;·&nbsp;
          TF-IDF = TF × IDF &nbsp;·&nbsp; zero-weight skills omitted
        </div>

        {/* Table */}
        <div style={{ overflowX:"auto" }}>
          <table style={{ width:"100%", borderCollapse:"collapse",
                          fontSize:11, fontFamily:"monospace" }}>
            <thead>
              <tr style={{ background:"#0f0f18" }}>
                {["Skill","df","TF = 1/N","IDF = ln(10/df)","TF-IDF"].map(h => (
                  <th key={h} style={{
                    textAlign: h==="Skill" ? "left" : "right",
                    padding:"7px 14px", color:"#3a3a5e",
                    fontWeight:600, fontSize:9, borderBottom:"1px solid #1a1a2e",
                  }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {activeSkills.map((skill, i) => {
                const e = resume.tfidfMap[skill];
                const maxVal = Math.max(...activeSkills.map(s => resume.tfidfMap[s]?.val || 0));
                const barPct = ((e?.val || 0) / maxVal * 100).toFixed(1);
                return (
                  <tr key={skill} style={{
                    borderBottom:"1px solid #13131e",
                    background: i%2===0 ? "#0f0f18" : "transparent",
                  }}>
                    <td style={{ padding:"6px 14px", color:"#a5b4fc" }}>{skill}</td>
                    <td style={{ padding:"6px 14px", textAlign:"right", color:"#4a4a6a" }}>
                      {resume.df[skill]}
                    </td>
                    <td style={{ padding:"6px 14px", textAlign:"right", color:"#4a4a6a" }}>
                      {e?.tf.toFixed(6)}
                    </td>
                    <td style={{ padding:"6px 14px", textAlign:"right", color:"#4a4a6a" }}>
                      {e?.idf.toFixed(6)}
                    </td>
                    <td style={{ padding:"6px 14px", textAlign:"right" }}>
                      <div style={{ display:"flex", alignItems:"center",
                                    gap:8, justifyContent:"flex-end" }}>
                        <div style={{ width:48, height:4, background:"#1e1e2e",
                                      borderRadius:2, overflow:"hidden" }}>
                          <div style={{ height:"100%", width:`${barPct}%`,
                                        background:"#6366f1", borderRadius:2 }} />
                        </div>
                        <span style={{ color:"#e2e2f0", fontWeight:600 }}>
                          {e?.val.toFixed(6)}
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════
//  TAB: VOCABULARY
// ══════════════════════════════════════════════════════════════════

function VocabTab({ vocab, resumes }) {
  const [filter, setFilter] = useState("");

  const dfMap = useMemo(() => {
    const m = {};
    vocab.forEach(s => { m[s] = resumes.filter(r => r.normalizedSkills.includes(s)).length; });
    return m;
  }, [vocab, resumes]);

  const filtered = vocab.filter(s => s.includes(filter.toLowerCase().trim()));

  return (
    <div>
      <SectionLabel>Shared Vocabulary — {vocab.length} canonical terms</SectionLabel>
      <p style={{ color:"#3a3a5e", fontSize:10, fontFamily:"monospace", marginBottom:14 }}>
        Union of all normalized + deduplicated resume skills. Alphabetically sorted.
        Each term shows its document frequency (df) and resulting IDF weight.
        High IDF = rare = more discriminative for ranking.
      </p>

      <input
        placeholder="filter vocabulary..."
        value={filter}
        onChange={e => setFilter(e.target.value)}
        style={{
          background:"#13131e", border:"1px solid #1e1e2e", color:"#e2e2f0",
          fontFamily:"monospace", fontSize:11, padding:"7px 12px",
          borderRadius:6, width:"100%", outline:"none", marginBottom:16,
          boxSizing:"border-box",
        }}
      />

      <div style={{ display:"grid", gridTemplateColumns:"repeat(auto-fill, minmax(195px,1fr))", gap:5 }}>
        {filtered.map(s => {
          const df = dfMap[s];
          const idf = Math.log(10 / df);
          const color = df === 1 ? "#6366f1" : df <= 3 ? "#eab308" : "#ef4444";
          return (
            <div key={s} style={{
              background:"#0f0f18", border:"1px solid #1a1a2e",
              borderRadius:6, padding:"7px 10px",
              display:"flex", alignItems:"center", gap:8,
            }}>
              <span style={{ color:"#2a2a40", fontSize:9, fontFamily:"monospace",
                             width:18, flexShrink:0 }}>
                {String(vocab.indexOf(s)).padStart(2,"0")}
              </span>
              <span style={{ color:"#b4b4d0", fontSize:10,
                             fontFamily:"monospace", flex:1 }}>{s}</span>
              <div style={{ textAlign:"right", flexShrink:0 }}>
                <div style={{ fontSize:9, color, fontFamily:"monospace" }}>df={df}</div>
                <div style={{ fontSize:9, color:"#3a3a5e", fontFamily:"monospace" }}>
                  idf={idf.toFixed(2)}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ marginTop:14, fontSize:9, color:"#3a3a5e", fontFamily:"monospace" }}>
        <span style={{ color:"#6366f1" }}>■</span> rare df=1 &nbsp;
        <span style={{ color:"#eab308" }}>■</span> moderate df 2–3 &nbsp;
        <span style={{ color:"#ef4444" }}>■</span> common df≥4 &nbsp;·&nbsp;
        Higher IDF = more discriminative for ranking
      </div>
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════
//  ROOT APP
// ══════════════════════════════════════════════════════════════════

export default function App() {
  const [activeTab, setActiveTab] = useState("results");

  // Run once — pure computation, deterministic, no side effects
  const { resumes, vocab, results } = useMemo(() => runEngine(), []);

  return (
    <div style={{ fontFamily:"'Courier New','Menlo',monospace",
                  background:"#0b0b10", minHeight:"100vh", color:"#e2e2e2" }}>

      {/* ── HEADER ─────────────────────────────────────────────── */}
      <div style={{ background:"linear-gradient(180deg,#0f0f1e,#0b0b10)",
                    borderBottom:"1px solid #1a1a2e", padding:"26px 24px 0" }}>
        <div style={{ maxWidth:900, margin:"0 auto" }}>

          <div style={{ display:"flex", alignItems:"flex-start", gap:16, flexWrap:"wrap" }}>
            <div style={{ flex:1 }}>
              <div style={{ fontSize:9, letterSpacing:4, color:"#3a3a5e",
                            textTransform:"uppercase", marginBottom:6 }}>
                Redrob AI Campus Hackathon · McKinley Rice
              </div>
              <h1 style={{ margin:0, fontSize:20, fontWeight:800,
                           color:"#fff", letterSpacing:-0.3, lineHeight:1.2 }}>
                Resume Matching Engine
              </h1>
              <p style={{ margin:"5px 0 0", color:"#3a3a5e", fontSize:10 }}>
                TF-IDF · Cosine Similarity · 10 Candidates · 3 JDs · Pure JS — zero external libraries
              </p>
            </div>

            {/* Stats */}
            <div style={{ display:"flex", gap:20 }}>
              {[
                { label:"Vocab",      value:vocab.length },
                { label:"Candidates", value:resumes.length },
                { label:"JDs",        value:results.length },
              ].map(s => (
                <div key={s.label} style={{ textAlign:"center" }}>
                  <div style={{ fontSize:20, fontWeight:800, color:"#6366f1",
                                lineHeight:1, fontFamily:"monospace" }}>{s.value}</div>
                  <div style={{ fontSize:9, color:"#3a3a5e", marginTop:2 }}>{s.label}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Tabs */}
          <div style={{ display:"flex", gap:2, marginTop:18 }}>
            {TABS.map(tab => (
              <button key={tab.id} onClick={() => setActiveTab(tab.id)} style={{
                padding:"8px 14px", borderRadius:"6px 6px 0 0",
                border:`1px solid ${activeTab===tab.id ? "#1e1e2e" : "transparent"}`,
                borderBottom: activeTab===tab.id ? "1px solid #0b0b10" : "1px solid #1a1a2e",
                background: activeTab===tab.id ? "#0b0b10" : "transparent",
                color: activeTab===tab.id ? "#e2e2f0" : "#3a3a5e",
                fontSize:11, fontFamily:"inherit", cursor:"pointer",
                display:"flex", alignItems:"center", gap:6,
                marginBottom: activeTab===tab.id ? -1 : 0,
                position:"relative", zIndex: activeTab===tab.id ? 1 : 0,
              }}>
                <span style={{ fontSize:12 }}>{tab.icon}</span>
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ── BODY ───────────────────────────────────────────────── */}
      <div style={{ maxWidth:900, margin:"0 auto", padding:"24px 16px 60px" }}>
        {activeTab==="results"  && <ResultsTab  results={results} />}
        {activeTab==="pipeline" && <PipelineTab resumes={resumes} />}
        {activeTab==="tfidf"   && <TFIDFTab    resumes={resumes} vocab={vocab} />}
        {activeTab==="vocab"   && <VocabTab    vocab={vocab}   resumes={resumes} />}
      </div>

      {/* ── FOOTER ─────────────────────────────────────────────── */}
      <div style={{ borderTop:"1px solid #1a1a2e", padding:"12px 24px",
                    textAlign:"center", fontFamily:"monospace",
                    fontSize:9, color:"#1e1e2e" }}>
        TF=1/N · IDF=ln(10/df) · TF-IDF=TF×IDF · Cosine(A,B)=(A·B)/(|A||B|) · Ties→alphabetical
      </div>
    </div>
  );
}