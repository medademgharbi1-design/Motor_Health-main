export type Language = 'en' | 'fr';
export type PredictionResponse = { predicted_class: string; confidence: number; probabilities: Record<string, number>; anomalous_features: string[]; feature_deviations?: Record<string, number>; warnings?: string[]; model_version?: string | null };
export type Source = { document: string; section: string; excerpt: string; score?: number };
export type RagResponse = { answer: string; sources: Source[] };
export type HistoryItem = { role: 'user' | 'assistant'; content: string };
export type RagRequest = { question: string; language: Language; history: HistoryItem[]; active_prediction: PredictionResponse | null };
export type ModelInfo = { model_name: string; model_params: Record<string, unknown>; version: string; trained_at: string; classes: string[]; features: string[]; raw_inputs: string[]; ignored_inputs: Record<string, string>; metrics: Record<string, unknown> };
export type SampleReading = { label: string; reading: Record<string, string | number> };
export const classes = ['sain', 'usure_roulements', 'surchauffe', 'desequilibre', 'surcharge'] as const;
export const classLabels: Record<string, [string, string]> = { sain: ['Healthy', 'Sain'], usure_roulements: ['Bearing wear', 'Usure roulements'], surchauffe: ['Overheating', 'Surchauffe'], desequilibre: ['Unbalance', 'Déséquilibre'], surcharge: ['Overload', 'Surcharge'] };
export function classLabel(key: string, language: Language) { return classLabels[key]?.[language === 'en' ? 0 : 1] ?? key.replaceAll('_', ' '); }
export const groups = [
 { en: 'Operating context', fr: 'Contexte de fonctionnement', icon: 'context', fields: [ ['temps_s','Elapsed time','Temps écoulé','s'] ] },
 { en: 'Electrical', fr: 'Électrique', icon: 'electric', fields: [ ['couple_charge_Nm','Load torque','Couple de charge','N·m'], ['tension_V','Voltage','Tension','V'], ['courant_A','Current','Courant','A'], ['puissance_W','Power','Puissance','W'] ] },
 { en: 'Kinematics & encoder', fr: 'Cinématique et encodeur', icon: 'encoder', fields: [ ['vitesse_encodeur_brute_RPM','Raw speed','Vitesse brute','RPM'], ['vitesse_encodeur_filtree_RPM','Filtered speed','Vitesse filtrée','RPM'], ['counts','Encoder counts','Impulsions encodeur','cts'], ['position_deg','Angular position','Position angulaire','°'] ] },
 { en: 'Thermal', fr: 'Thermique', icon: 'thermal', fields: [ ['temperature_mesuree_C','Measured temperature','Température mesurée','°C'], ['temperature_filtree_C','Filtered temperature','Température filtrée','°C'] ] },
 { en: 'Vibration', fr: 'Vibrations', icon: 'vibration', fields: [ ['ax_g','X-axis acceleration','Accélération axe X','g'], ['ay_g','Y-axis acceleration','Accélération axe Y','g'], ['az_g','Z-axis acceleration','Accélération axe Z','g'], ['az_dynamique_g','Dynamic Z-axis','Axe Z dynamique','g'], ['vibration_rms_g','RMS vibration','Vibration RMS','g'] ] },
] as const;
// Inputs accepted by the API (so a raw mesures_capteurs.csv row can be sent as-is) but not used by the model.
export const ignoredInputs: Record<string, [string, string]> = {
 temps_s: ['Elapsed time identifies the position in a recording, not the motor condition (leakage).', 'Le temps écoulé situe la mesure dans l’enregistrement, pas l’état du moteur (fuite de données).'],
 counts: ['Cumulative encoder counter: it grows with time and resets at every restart (leakage).', 'Compteur cumulatif : il croît avec le temps et repart de zéro à chaque redémarrage (fuite de données).'],
 position_deg: ['Cumulative shaft angle: it grows with time (leakage).', 'Angle cumulé de l’arbre : il croît avec le temps (fuite de données).'],
 couple_charge_Nm: ['Constant (0 N·m) in every training recording: nothing to learn from.', 'Constant (0 N·m) dans tous les enregistrements : rien à apprendre.'],
 tension_V: ['Constant (12 V) in every training recording: nothing to learn from.', 'Constant (12 V) dans tous les enregistrements : rien à apprendre.'],
 az_g: ['Redundant: az_g = dynamic Z-axis + 1 g.', 'Redondant : az_g = axe Z dynamique + 1 g.'],
};
export const modelInputCount = 1 + groups.reduce((total, group) => total + group.fields.filter(([key]) => !(key in ignoredInputs)).length, 0);
export type SensorField = (typeof groups)[number]['fields'][number][0];
export type Telemetry = Record<SensorField, number> & { phase: 'demarrage' | 'regime' };
type TypicalReading = Omit<Record<SensorField, number>, 'couple_charge_Nm' | 'tension_V'>;
// Typical steady-state readings of each class, taken from the held-out test block of mesures_capteurs.csv.
const typical: Record<(typeof classes)[number], TypicalReading> = {
 sain: { courant_A: 0.0460083, puissance_W: 0.5521, vitesse_encodeur_brute_RPM: 126.471, vitesse_encodeur_filtree_RPM: 126.01, counts: 15278, position_deg: 13480.6, temps_s: 18.008, temperature_mesuree_C: 25.1875, temperature_filtree_C: 25.0725, ax_g: -0.0227834, ay_g: -0.000217286, az_g: 0.981634, az_dynamique_g: -0.0183659, vibration_rms_g: 0.0250589 },
 usure_roulements: { courant_A: 0.0861723, puissance_W: 1.03407, vitesse_encodeur_brute_RPM: 120.588, vitesse_encodeur_filtree_RPM: 120.637, counts: 47777, position_deg: 42156.2, temps_s: 58.382, temperature_mesuree_C: 25.75, temperature_filtree_C: 25.265, ax_g: 0.0149267, ay_g: 0.01192, az_g: 0.991412, az_dynamique_g: -0.00858846, vibration_rms_g: 0.0452969 },
 surchauffe: { courant_A: 0.0460083, puissance_W: 0.5521, vitesse_encodeur_brute_RPM: 125, vitesse_encodeur_filtree_RPM: 126.012, counts: 34412, position_deg: 30363.5, temps_s: 40.34, temperature_mesuree_C: 28.25, temperature_filtree_C: 28.0325, ax_g: 0.0148387, ay_g: -0.000402494, az_g: 1.02164, az_dynamique_g: 0.0216403, vibration_rms_g: 0.0249631 },
 desequilibre: { courant_A: 0.0460678, puissance_W: 0.552814, vitesse_encodeur_brute_RPM: 126.471, vitesse_encodeur_filtree_RPM: 126.002, counts: 33159, position_deg: 29257.9, temps_s: 38.878, temperature_mesuree_C: 25.3125, temperature_filtree_C: 25.0875, ax_g: -0.0546028, ay_g: -0.0689994, az_g: 0.954357, az_dynamique_g: -0.0456426, vibration_rms_g: 0.103091 },
 surcharge: { courant_A: 0.232934, puissance_W: 2.7952, vitesse_encodeur_brute_RPM: 101.471, vitesse_encodeur_filtree_RPM: 101.374, counts: 19386, position_deg: 17105.3, temps_s: 28.316, temperature_mesuree_C: 25.5, temperature_filtree_C: 25.9225, ax_g: -0.0118384, ay_g: -0.0141222, az_g: 0.987013, az_dynamique_g: -0.0129871, vibration_rms_g: 0.0250556 },
};
export const healthy: Telemetry = { phase: 'regime', couple_charge_Nm: 0, tension_V: 12, ...typical.sain };
export type FormValues = Record<string, string>;
export function presetValues(key: string): FormValues {
 const values = { ...healthy, ...(key in typical ? typical[key as keyof typeof typical] : {}) };
 return Object.fromEntries(Object.entries(values).map(([k, v]) => [k, String(v)]));
}
export function readingToForm(reading: Record<string, string | number>): FormValues {
 const values: FormValues = { phase: String(reading['phase'] ?? 'regime') };
 for (const group of groups) for (const [key] of group.fields) values[key] = String(reading[key] ?? '');
 return values;
}
export function coerceTelemetry(values: FormValues): Telemetry {
 const result: Record<string, string | number> = { phase: values['phase'] ?? 'regime' };
 if (!['regime', 'demarrage'].includes(String(result['phase']))) throw new Error('phase');
 for (const group of groups) for (const [key] of group.fields) {
  const value = Number(values[key]);
  if (!Number.isFinite(value) || values[key]?.trim() === '') throw new Error(key);
  result[key] = key === 'counts' ? Math.round(value) : value;
 }
 return result as Telemetry;
}
// Healthy steady-state reference (median, robust scale) of the backend model, for the offline preview.
const healthyReference: Record<string, [number, number]> = { courant_A: [0.0460083, 0.004024], puissance_W: [0.5521, 0.04828], vitesse_encodeur_brute_RPM: [126.407, 0.6293], vitesse_encodeur_filtree_RPM: [125.996, 0.7685], temperature_mesuree_C: [25.0625, 0.3706], temperature_filtree_C: [25.07, 0.0593], ax_g: [0, 0.02027], ay_g: [0, 0.0206], az_dynamique_g: [0, 0.02028], vibration_rms_g: [0.025005, 0.001527] };
export function mockPrediction(values: Telemetry): PredictionResponse {
 // Offline approximation of the model: thresholds halfway between the steady-state signatures of the recordings.
 let key = 'sain';
 if (values.courant_A > 0.16) key = 'surcharge';
 else if (values.vibration_rms_g > 0.075) key = 'desequilibre';
 else if (values.vibration_rms_g > 0.035 || values.courant_A > 0.066) key = 'usure_roulements';
 else if (values.temperature_filtree_C > 25.35) key = 'surchauffe';
 const deviations = Object.fromEntries(Object.entries(healthyReference).map(([field, [median, scale]]) => [field, Math.round((values[field as SensorField] - median) / scale * 100) / 100]));
 const anomalies = Object.entries(deviations).filter(([, z]) => Math.abs(z) >= 4).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5).map(([field]) => field);
 const warnings = values.phase === 'demarrage' ? ['Start-up transient: the offline preview only knows steady-state signatures.'] : [];
 return { predicted_class: key, confidence: .972, probabilities: Object.fromEntries(classes.map(c => [c, c === key ? .972 : .007])), anomalous_features: anomalies, feature_deviations: deviations, warnings, model_version: 'offline-preview' };
}
export function mockRag(request: RagRequest): RagResponse {
 const fr = request.language === 'fr'; const prediction = request.active_prediction;
 const state = prediction ? classLabel(prediction.predicted_class, request.language) : (fr ? 'non évalué' : 'not evaluated');
 const fault = prediction && prediction.predicted_class !== 'sain';
 return { answer: fr ? `### Évaluation technique\nÉtat du moteur : **${state}**. ${fault ? 'Une anomalie est présente dans les mesures jointes.' : 'Les mesures disponibles ne signalent pas de défaut critique.'}\n\n1. ${fault ? 'Arrêter le moteur en toute sécurité avant toute inspection.' : 'Continuer la surveillance des tendances de température et de vibration.'}\n2. Vérifier les roulements, les fixations et l’alignement de l’arbre.\n3. Comparer le courant et la température aux limites du fabricant.\n\n**Simulation hors ligne** — recommandations illustratives, à confirmer avec la documentation du fabricant.` : `### Technical assessment\nMotor condition: **${state}**. ${fault ? 'The attached telemetry indicates an abnormal operating condition.' : 'The available readings do not indicate a critical fault.'}\n\n1. ${fault ? 'Safely stop and isolate the motor before inspection.' : 'Continue monitoring temperature and vibration trends.'}\n2. Inspect bearings, mounting bolts, and shaft alignment.\n3. Compare current draw and temperature against manufacturer limits.\n\n**Offline simulation** — illustrative guidance; verify against manufacturer documentation.`, sources: [{ document: fr ? 'Guide de maintenance — exemple simulé' : 'Maintenance handbook — simulated example', section: fr ? '4.2 · Inspection du moteur' : '4.2 · Motor inspection', excerpt: fr ? 'Isoler l’alimentation avant toute intervention. Contrôler les roulements et l’alignement.' : 'Isolate the power supply before maintenance. Inspect bearing condition and shaft alignment.', score: .94 }] };
}
