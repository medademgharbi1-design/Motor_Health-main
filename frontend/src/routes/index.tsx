import { createFileRoute } from '@tanstack/react-router';
import { useEffect, useRef, useState } from 'react';
import { Activity, ArrowUp, ArrowUpRight, Check, ChevronDown, CircleDot, Cpu, Dices, FileText, Gauge, Loader2, Moon, RotateCcw, Settings2, ShieldCheck, Sun, Terminal, Thermometer, TriangleAlert, Waves, X, Zap } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import { Button } from '@/components/ui/button';
import { MotorSchematic } from '@/features/diagnostics/MotorSchematic';
import { classes, classLabel, coerceTelemetry, groups, ignoredInputs, mockPrediction, mockRag, modelInputCount, presetValues, readingToForm, type FormValues, type Language, type ModelInfo, type PredictionResponse, type RagResponse } from '@/features/diagnostics/model';
import { ApiError, getBaseUrl, getModelInfo, getRandomSample, predict, queryRag, saveBaseUrl, testHealth } from '@/services/api';

export const Route = createFileRoute('/')({
 head: () => ({ meta: [
  { title: 'Diagnostic Workspace | Motor Diagnostics & Maintenance System' },
  { name: 'description', content: 'Analyze motor sensor telemetry, assess motor health, and consult a contextual technical maintenance assistant in English or French.' },
  { property: 'og:title', content: 'Motor Diagnostics — Diagnostic Workspace' },
  { property: 'og:description', content: 'Industrial sensor telemetry, motor health predictions, and contextual maintenance diagnostics.' },
  { property: 'og:type', content: 'website' }, { name: 'twitter:card', content: 'summary_large_image' },
 ] }),
 component: Index,
});

type Message = { role: 'user' | 'assistant'; content: string; time: string; sources?: RagResponse['sources'] };
type Issue = { type: 'api'; error: unknown } | { type: 'field'; field: string } | { type: 'url' } | null;
const groupIcons = { context: Gauge, electric: Zap, encoder: CircleDot, thermal: Thermometer, vibration: Waves };
function Toggle({ checked, onChange, label }: { checked: boolean; onChange: () => void; label: string }) {
 return <Button type="button" variant="ghost" role="switch" aria-checked={checked} aria-label={label} className="switch" onClick={onChange}><span className="switch-thumb" /></Button>;
}
function Index() {
 const [language, setLanguage] = useState<Language>('en');
 const [dark, setDark] = useState(false);
 const [configOpen, setConfigOpen] = useState(false);
 const [url, setUrl] = useState('http://localhost:8000');
 const [status, setStatus] = useState<'checking' | 'connected' | 'offline'>('checking');
 const [mock, setMock] = useState(false);
 const [configIssue, setConfigIssue] = useState<Issue>(null);
 const [form, setForm] = useState<FormValues>(() => presetValues('sain'));
 const [preset, setPreset] = useState<string>('sain');
 const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
 const [predictionMock, setPredictionMock] = useState(false);
 const [predicting, setPredicting] = useState(false);
 const [predictionIssue, setPredictionIssue] = useState<Issue>(null);
 const [attach, setAttach] = useState(true);
 const [question, setQuestion] = useState('');
 const [messages, setMessages] = useState<Message[]>([]);
 const [sending, setSending] = useState(false);
 const [chatIssue, setChatIssue] = useState<Issue>(null);
 const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
 const [sampleLabel, setSampleLabel] = useState<string | null>(null);
 const [sampling, setSampling] = useState(false);
 const chatFeed = useRef<HTMLDivElement>(null);
 const healthVersion = useRef(0);
 const predictionLock = useRef(false);
 const chatLock = useRef(false);
 const t = (en: string, fr: string) => language === 'en' ? en : fr;
 const connectionHint = t('Check the HTTPS tunnel, allowed CORS origin, and backend server status.', 'Vérifiez le tunnel HTTPS, l’origine CORS autorisée et le serveur API.');
 async function checkConnection() {
  const version = ++healthVersion.current;
  setStatus('checking'); setConfigIssue(null);
  try {
   await testHealth(); if (version === healthVersion.current) setStatus('connected');
   getModelInfo().then(info => { if (version === healthVersion.current) setModelInfo(info); }).catch(() => { if (version === healthVersion.current) setModelInfo(null); });
  }
  catch (error) { if (version === healthVersion.current) { setStatus('offline'); setModelInfo(null); setConfigIssue({ type: 'api', error }); } }
 }
 async function loadHeldOutSample() {
  if (sampling) return;
  setSampling(true); setPredictionIssue(null);
  try { const sample = await getRandomSample(); setForm(readingToForm(sample.reading)); setPreset(''); setSampleLabel(sample.label); setPrediction(null); }
  catch (error) { setPredictionIssue({ type: 'api', error }); }
  finally { setSampling(false); }
 }
 const metric = (key: string) => { const value = modelInfo?.metrics[key]; return typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : '—'; };
 useEffect(() => {
  setUrl(getBaseUrl());
  const savedLang = localStorage.getItem('MOTOR_LANGUAGE');
  if (savedLang === 'en' || savedLang === 'fr') setLanguage(savedLang);
  setDark(localStorage.getItem('MOTOR_THEME') === 'dark');
  void checkConnection();
 }, []);
 useEffect(() => { document.documentElement.classList.toggle('dark', dark); localStorage.setItem('MOTOR_THEME', dark ? 'dark' : 'light'); }, [dark]);
 useEffect(() => { document.documentElement.lang = language; localStorage.setItem('MOTOR_LANGUAGE', language); }, [language]);
 useEffect(() => { chatFeed.current?.scrollTo({ top: chatFeed.current.scrollHeight, behavior: 'instant' }); }, [messages, sending]);
 function issueText(issue: Issue): string {
  if (!issue) return '';
  if (issue.type === 'url') return t('Enter a valid HTTP or HTTPS backend URL.', 'Saisissez une URL API HTTP ou HTTPS valide.');
  if (issue.type === 'field') { const field = groups.flatMap(group => [...group.fields]).find(([key]) => key === issue.field); return `${field ? field[language === 'en' ? 1 : 2] : issue.field}: ${t('enter a valid number.', 'saisissez un nombre valide.')}`; }
  const error = issue.error;
  if (error instanceof ApiError) {
   if (error.kind === 'timeout') return t('Request timed out. Check the server and retry.', 'Délai dépassé. Vérifiez le serveur et réessayez.');
   if (error.kind === 'network') return connectionHint;
   if (error.kind === 'format') return t('The API returned an unexpected or non-JSON response.', 'L’API a renvoyé une réponse inattendue ou non JSON.');
   return t('API request failed: ', 'Échec de la requête API : ') + error.message;
  }
  return t('The request could not be completed. Please retry.', 'Impossible de terminer la requête. Réessayez.');
 }
 async function runPrediction() {
  if (predictionLock.current) return;
  setPredictionIssue(null);
  let values;
  try { values = coerceTelemetry(form); } catch (error) { setPredictionIssue({ type: 'field', field: error instanceof Error ? error.message : '' }); return; }
  predictionLock.current = true; setPredicting(true);
  try {
   if (mock) await new Promise(resolve => setTimeout(resolve, 500));
   const result = mock ? mockPrediction(values) : await predict(values);
   setPrediction(result); setPredictionMock(mock);
  } catch (error) { setPredictionIssue({ type: 'api', error }); }
  finally { setPredicting(false); predictionLock.current = false; }
 }
 async function sendQuestion() {
  const text = question.trim(); if (!text || chatLock.current) return;
  const body = { question: text, language, history: messages.map(({ role, content }) => ({ role, content })), active_prediction: attach ? prediction : null };
  chatLock.current = true; setSending(true); setChatIssue(null);
  const time = new Date().toLocaleTimeString('en-GB', { hour12: false });
  setMessages(current => [...current, { role: 'user', content: text, time }]); setQuestion('');
  try {
   if (mock) await new Promise(resolve => setTimeout(resolve, 650));
   const response = mock ? mockRag(body) : await queryRag(body);
   setMessages(current => [...current, { role: 'assistant', content: response.answer, sources: response.sources, time: new Date().toLocaleTimeString('en-GB', { hour12: false }) }]);
  } catch (error) { setChatIssue({ type: 'api', error }); setQuestion(text); }
  finally { setSending(false); chatLock.current = false; }
 }
 const suggestions = [t('What are the early signs of bearing wear?', 'Quels sont les premiers signes d’usure des roulements ?'), t('How should I investigate high motor temperature?', 'Comment analyser une température moteur élevée ?'), t('Recommend a preventive maintenance checklist.', 'Proposez une liste de maintenance préventive.')];
 const statusText = mock ? t('MOCK MODE', 'MODE SIMULATION') : status === 'connected' ? t('API CONNECTED', 'API CONNECTÉE') : status === 'checking' ? t('CONNECTING', 'CONNEXION') : t('API OFFLINE', 'API HORS LIGNE');
 return <div>
  <header className="app-header"><div className="header-inner">
   <div className="brand"><div className="brand-mark"><Activity size={19} /></div><div><h1>{t('MOTOR DIAGNOSTICS & MAINTENANCE SYSTEM', 'SYSTEME DE DIAGNOSTIC ET MAINTENANCE MOTEUR')}</h1><div className="brand-sub mono">{t('INDUSTRIAL INTELLIGENCE / ENGINEERING WORKSPACE', 'INTELLIGENCE INDUSTRIELLE / ESPACE TECHNIQUE')}</div></div></div>
   <div className="header-actions"><span className={`status-pill mono ${!mock && status === 'offline' ? 'offline' : ''}`} title={!mock && status === 'offline' ? connectionHint : statusText}><span className="status-dot" />{statusText}</span><Button variant="ghost" size="icon" aria-label={t('API endpoint configuration', 'Configuration de l’API')} title={t('API endpoint configuration', 'Configuration de l’API')} aria-expanded={configOpen} onClick={() => setConfigOpen(!configOpen)}><Settings2 /></Button><div className="language-control mono"><Button variant="ghost" aria-pressed={language === 'fr'} onClick={() => setLanguage('fr')}>FR</Button><span className="text-muted-foreground">|</span><Button variant="ghost" aria-pressed={language === 'en'} onClick={() => setLanguage('en')}>EN</Button></div><Button variant="ghost" size="icon" aria-label={t(dark ? 'Switch to light mode' : 'Switch to dark mode', dark ? 'Activer le thème clair' : 'Activer le thème sombre')} title={t(dark ? 'Light mode' : 'Dark mode', dark ? 'Thème clair' : 'Thème sombre')} onClick={() => setDark(!dark)}>{dark ? <Sun /> : <Moon />}</Button></div>
  </div></header>
  {configOpen && <section className="config"><div className="config-inner"><label className="config-label mono" htmlFor="api-url">{t('API ENDPOINT CONFIG', 'CONFIGURATION API')}</label><input id="api-url" className="mono" value={url} onChange={e => setUrl(e.target.value)} spellCheck={false} placeholder="https://motor-api.example.com" /><Button variant="outline" size="sm" onClick={() => { try { saveBaseUrl(url); setUrl(getBaseUrl()); void checkConnection(); } catch { setConfigIssue({ type: 'url' }); } }}><Check />{t('SAVE', 'ENREGISTRER')}</Button><Button variant="outline" size="sm" disabled={status === 'checking'} onClick={() => void checkConnection()}>{status === 'checking' ? <Loader2 className="animate-spin" /> : <Activity />}{t('TEST CONNECTION', 'TESTER LA CONNEXION')}</Button><span className="switch-label"><Toggle checked={mock} onChange={() => setMock(!mock)} label={t('Mock mode (offline preview)', 'Mode simulation (aperçu hors ligne)')} /><span>{t('MOCK MODE (OFFLINE PREVIEW)', 'MODE SIMULATION (APERÇU HORS LIGNE)')}</span></span>{configIssue && <p className="config-hint">{issueText(configIssue)}</p>}</div></section>}
  <main className="workspace">
   <div className="workspace-title"><div><h2>{t('Diagnostic workspace', 'Espace de diagnostic')}<span className="text-primary">.</span></h2><p>{t('Motor health monitoring & technical maintenance', 'Surveillance de l’état moteur et maintenance technique')}</p></div><span className="workspace-indicator mono"><span className="status-dot" />{mock ? t('OFFLINE SIMULATION', 'SIMULATION HORS LIGNE') : t('LIVE WORKSPACE', 'ESPACE EN DIRECT')}</span></div>
   <div className="workspace-grid">
    <section className="telemetry-panel" aria-labelledby="telemetry-heading">
     <div className="panel-header"><h3 id="telemetry-heading" className="panel-heading"><span className="panel-number mono">01</span><span className="text-muted-foreground mono">//</span>{t('SENSOR TELEMETRY & HEALTH PREDICTION', 'TÉLÉMESURE CAPTEURS ET PRÉDICTION D’ÉTAT')}</h3><Activity /></div>
     <form className="sensor-form" noValidate onSubmit={e => { e.preventDefault(); void runPrediction(); }}>
      <span className="eyebrow mono">{t('QUICK PRESETS', 'PRÉRÉGLAGES RAPIDES')}</span><div className="presets">{classes.map(key => <Button key={key} type="button" variant="outline" aria-pressed={preset === key} onClick={() => { setPreset(key); setForm(presetValues(key)); setSampleLabel(null); setPredictionIssue(null); }}>{key === 'sain' && <ShieldCheck className="!size-3" />}{classLabel(key, language)}</Button>)}<Button type="button" variant="outline" className="sample-button" disabled={mock || status !== 'connected' || sampling} title={t('Load a random real reading from the held-out test block (never seen during training). Its true class is revealed after the prediction.', 'Charger une mesure réelle aléatoire du bloc de test (jamais vue pendant l’entraînement). Sa vraie classe est révélée après la prédiction.')} onClick={() => void loadHeldOutSample()}>{sampling ? <Loader2 className="!size-3 animate-spin" /> : <Dices className="!size-3" />}{t('Real test reading', 'Mesure de test réelle')}</Button></div>
      {groups.map((group, index) => { const Icon = groupIcons[group.icon]; return <section className="sensor-group" key={group.icon}><h4 className="group-title mono"><Icon />{language === 'en' ? group.en.toUpperCase() : group.fr.toUpperCase()}</h4><div className={`field-grid ${group.fields.length === 4 ? 'four' : group.fields.length === 5 ? 'five' : ''}`}>
       {index === 0 && <label><span className="field-label">{t('Operating phase', 'Phase de fonctionnement')}</span><div className="input-wrap"><select aria-label={t('Operating phase', 'Phase de fonctionnement')} value={form['phase']} onChange={e => { setForm(current => ({ ...current, phase: e.target.value })); setPreset(''); setSampleLabel(null); }}><option value="regime">{t('Steady state', 'Régime permanent')}</option><option value="demarrage">{t('Startup', 'Démarrage')}</option></select></div></label>}
       {group.fields.map(([key, en, fr, unit]) => { const ignored = ignoredInputs[key]; return <label key={key} className={ignored ? 'ignored-field' : undefined} title={ignored ? `${t('Not used by the model', 'Non utilisé par le modèle')}: ${ignored[language === 'en' ? 0 : 1]}` : undefined}><span className="field-label">{t(en, fr)}{ignored && <span className="ignored-tag mono">{t('not used', 'non utilisé')}</span>}</span><div className="input-wrap"><input type="number" step="any" aria-label={t(en, fr)} aria-invalid={predictionIssue?.type === 'field' && predictionIssue.field === key} value={form[key] ?? ''} onChange={e => { setForm(current => ({ ...current, [key]: e.target.value })); setPreset(''); setSampleLabel(null); }} /><span className="unit">{unit}</span></div></label>; })}
      </div></section>; })}
      {predictionIssue && <div className="error-notice" role="alert"><TriangleAlert size={14} /><span>{issueText(predictionIssue)}</span></div>}
      <div className="run-row"><Button type="submit" className="run-button mono" disabled={predicting}><span>{predicting ? <Loader2 className="animate-spin" /> : <Activity />}{predicting ? t('ANALYZING TELEMETRY', 'ANALYSE EN COURS') : t('RUN HEALTH PREDICTION', 'LANCER LA PRÉDICTION')}</span><ArrowUpRight /></Button><Button type="button" variant="outline" size="icon" aria-label={t('Reset telemetry', 'Réinitialiser la télémesure')} title={t('Reset telemetry', 'Réinitialiser la télémesure')} onClick={() => { setForm(presetValues('sain')); setPreset('sain'); setSampleLabel(null); setPrediction(null); setPredictionIssue(null); }}><RotateCcw /></Button></div>
      <div className="form-meta mono"><span>{t(`17 inputs · ${modelInputCount} used by the model`, `17 entrées · ${modelInputCount} utilisées par le modèle`)}</span><span>POST /api/predict</span></div>
     </form>
     <div className="prediction-output" aria-live="polite"><div className="output-heading mono"><span><Terminal size={12} />{t('PREDICTION OUTPUT', 'RÉSULTAT DE PRÉDICTION')}</span><span className="text-muted-foreground">{prediction ? predictionMock ? t('SIMULATED RESULT', 'RÉSULTAT SIMULÉ') : t('ANALYSIS COMPLETE', 'ANALYSE TERMINÉE') : t('AWAITING PREDICTION', 'EN ATTENTE')}</span></div>
      {!prediction ? <div className="empty-output"><div className="empty-output-icon"><Gauge size={19} /></div><div><strong>{t('No prediction recorded', 'Aucune prédiction enregistrée')}</strong><p>{sampleLabel ? t('Real held-out reading loaded: run the prediction to compare with its true class.', 'Mesure de test réelle chargée : lancez la prédiction pour la comparer à sa vraie classe.') : t('Run a prediction to assess motor health.', 'Lancez une prédiction pour évaluer le moteur.')}</p></div></div> : <>{sampleLabel && <p className="sample-truth mono">{sampleLabel === prediction.predicted_class ? <Check size={12} className="match" /> : <X size={12} className="mismatch" />}<span>{t('Held-out test reading · true class:', 'Mesure de test · vraie classe :')} <strong>{classLabel(sampleLabel, language)}</strong></span></p>}<div className="result-summary"><span className={`result-badge ${prediction.predicted_class !== 'sain' ? 'fault' : ''}`}>{classLabel(prediction.predicted_class, language)}</span><span className="mono text-xs">{(prediction.confidence * 100).toFixed(1)}% <span className="text-muted-foreground">{t('confidence', 'confiance')}</span></span></div>{Array.from(new Set([...classes, ...Object.keys(prediction.probabilities)])).map(key => <div className="probability" key={key}><span>{classLabel(key, language)}</span><progress className={`probability-track ${key !== 'sain' && prediction.predicted_class === key ? 'fault' : ''}`} value={Math.max(0, Math.min(1, prediction.probabilities[key] ?? 0))} max={1} aria-label={classLabel(key, language)} /><span className="mono text-right">{((prediction.probabilities[key] ?? 0) * 100).toFixed(1)}%</span></div>)}<div className="anomalies"><span className="eyebrow mono" title={t('Robust z-score versus the healthy motor reference', 'Score z robuste par rapport au moteur sain de référence')}>{t('FLAGGED FEATURES · DEVIATION VS HEALTHY', 'PARAMÈTRES SIGNALÉS · ÉCART AU SAIN')}</span><div className="anomaly-list">{prediction.anomalous_features.length ? prediction.anomalous_features.map(key => { const z = prediction.feature_deviations?.[key]; return <span key={key} className="mono">{key}{typeof z === 'number' ? ` · z=${z > 0 ? '+' : ''}${z.toFixed(1)}` : ''}</span>; }) : <p className="text-muted-foreground text-xs">{t('No anomalous features detected.', 'Aucun paramètre anormal détecté.')}</p>}</div></div>{prediction.warnings && prediction.warnings.length > 0 && <ul className="prediction-warnings">{prediction.warnings.map(warning => <li key={warning}><TriangleAlert size={12} /><span>{warning}</span></li>)}</ul>}</>}
      {modelInfo && !mock && <div className="model-strip mono" title={t('Validated with blocked, purged time-series cross-validation; tested on the last 20 % of every recording.', 'Validé par validation croisée temporelle par blocs avec purge ; testé sur les derniers 20 % de chaque enregistrement.')}><span>{t('MODEL', 'MODÈLE')} <strong>{modelInfo.model_name.replaceAll('_', ' ')}</strong> v{modelInfo.version}</span><span>{t('CV MACRO-F1', 'MACRO-F1 VC')} <strong>{metric('cv_macro_f1_mean')}</strong></span><span>{t('TEST ACCURACY', 'EXACTITUDE TEST')} <strong>{metric('test_accuracy')}</strong></span><span>{t('WITH 10% NOISE', 'AVEC 10% DE BRUIT')} <strong>{metric('test_accuracy_with_10pct_noise')}</strong></span></div>}
     </div>
    </section>
    <section className="assistant-panel" aria-labelledby="assistant-heading"><div className="panel-header"><h3 id="assistant-heading" className="panel-heading"><span className="panel-number mono">02</span><span className="text-muted-foreground mono">//</span><span>{t('TECHNICAL MAINTENANCE ASSISTANT', 'ASSISTANT TECHNIQUE DE MAINTENANCE')} <span className="text-muted-foreground mono">(RAG)</span></span></h3><Cpu /></div>
     <div className="context-bar"><span className="switch-label"><Toggle checked={attach} onChange={() => setAttach(!attach)} label={t('Attach prediction context', 'Joindre le contexte de prédiction')} /><span>{t('Attach prediction context', 'Joindre le contexte de prédiction')}</span></span><span className="context-state mono">{!attach ? t('CONTEXT DETACHED', 'CONTEXTE DÉTACHÉ') : prediction ? classLabel(prediction.predicted_class, language).toUpperCase() : t('NO ACTIVE PREDICTION', 'AUCUNE PRÉDICTION ACTIVE')}</span></div>
     <div className="assistant-body">
      {messages.length === 0 ? <div className="assistant-empty"><MotorSchematic /><span className="eyebrow mono">• {t('RETRIEVAL-AUGMENTED', 'RECHERCHE AUGMENTÉE')}</span><h3>{t('Ready for your next diagnosis.', 'Prêt pour votre prochain diagnostic.')}</h3><p>{t('Technical guidance, grounded in maintenance documentation.', 'Conseils techniques fondés sur la documentation de maintenance.')}</p></div> : <div className="chat-feed" ref={chatFeed} role="log" aria-live="polite">{messages.map((message, index) => <article className="log-message" key={index}><div className="log-meta mono">{message.role === 'user' ? <Terminal size={12} /> : <Cpu size={12} />}<span>{message.role === 'user' ? t('OPERATOR', 'OPÉRATEUR') : t('SYSTEM ASSISTANT', 'ASSISTANT SYSTÈME')}</span><time>{message.time}</time></div><div className="log-content">{message.role === 'assistant' ? <ReactMarkdown>{message.content}</ReactMarkdown> : <p>{message.content}</p>}</div>{message.sources && message.sources.length > 0 && <details className="sources"><summary className="mono">{t('REFERENCED DOCUMENTS', 'DOCUMENTS DE RÉFÉRENCE')} ({message.sources.length})</summary>{message.sources.map((source, n) => <div className="source" key={n}><strong>{source.document}</strong><p className="mono">{source.section}{typeof source.score === 'number' ? ` · ${(source.score * 100).toFixed(1)}%` : ''}</p><p>{source.excerpt}</p></div>)}</details>}</article>)}{sending && <div className="log-meta mono text-muted-foreground"><Loader2 size={13} className="animate-spin" />{t('CONSULTING MAINTENANCE DOCUMENTS…', 'CONSULTATION DES DOCUMENTS…')}</div>}</div>}
      {messages.length === 0 && <div className="suggestions"><span className="eyebrow mono">{t('SUGGESTED QUERIES', 'QUESTIONS SUGGÉRÉES')}</span>{suggestions.map(text => <Button key={text} type="button" variant="outline" onClick={() => setQuestion(text)}>{text}<ArrowUpRight /></Button>)}</div>}
      {chatIssue && <div className="error-notice" role="alert"><TriangleAlert size={14} /><span>{issueText(chatIssue)}</span></div>}
      <form className="composer" onSubmit={e => { e.preventDefault(); void sendQuestion(); }}><textarea aria-label={t('Technical maintenance question', 'Question de maintenance technique')} placeholder={t('Ask a technical maintenance question…', 'Posez une question de maintenance technique…')} value={question} onChange={e => setQuestion(e.target.value)} disabled={sending} /><div className="composer-bottom mono"><span><FileText size={10} />POST /api/rag/query</span><Button type="submit" size="icon" disabled={sending || !question.trim()} aria-label={t('Send question', 'Envoyer la question')} title={t('Send question', 'Envoyer la question')}>{sending ? <Loader2 className="animate-spin" /> : <ArrowUp />}</Button></div></form>
      <p className="assistant-disclaimer">{t('Verify recommendations against manufacturer procedures.', 'Vérifiez les recommandations selon les procédures du fabricant.')}</p>
     </div>
    </section>
   </div>
  </main>
  <footer className="app-footer mono"><span>{t('MOTOR DIAGNOSTICS', 'DIAGNOSTIC MOTEUR')} &nbsp; / &nbsp;{t('ENGINEERING WORKSPACE', 'ESPACE TECHNIQUE')}</span><span>{statusText} &nbsp; • &nbsp; v1.0</span></footer>
 </div>;
}
