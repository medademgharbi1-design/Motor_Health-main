# Motor fault guide — sensor signatures and maintenance actions

This guide is the default knowledge base of the maintenance assistant (RAG). It describes
the five conditions recognised by the diagnosis model and what to do about each one.
Signature values come from the reference recordings in `data/raw/mesures_capteurs.csv`
(12 V DC gear motor, encoder, temperature probe and 3-axis accelerometer sampled at 500 Hz).
Always confirm with the manufacturer documentation of your own motor.

## Safety before any inspection

Stop the motor and isolate the power supply before any intervention (lockout / tagout).
Wait for the shaft to stop and for the housing to cool down. Check that no residual
voltage is present. Never inspect bearings, couplings or windings on a running motor.

## Healthy motor (sain)

Reference steady-state values: current about 0.046 A, power about 0.55 W at 12 V,
output speed about 126 RPM, vibration RMS about 0.025 g, temperature stable around the
ambient temperature (about 25 °C). Keep monitoring trends: a slow drift of current,
temperature or vibration is the earliest sign of degradation. Recommended routine:
monthly visual inspection, quarterly check of mounting bolts and connections, trend
review of current, temperature and vibration.

## Bearing wear (usure_roulements)

Signature: vibration RMS about 1.8 times the healthy level (about 0.045 g), a dominant
vibration component at twice the motor rotation frequency, current about 1.9 times the
healthy level (extra friction torque) and output speed about 4 % lower (about 121 RPM).
Temperature rises slightly because friction losses heat the bearings.
Early signs of bearing wear: increasing vibration RMS, new high-frequency vibration
components, audible noise (grinding, rumbling), slowly increasing no-load current.
Actions: plan a stop, check bearing play by hand, inspect lubrication (dry, contaminated
or excess grease), check shaft alignment and belt or coupling tension, replace both
bearings if play, pitting or noise is found, then re-check vibration after restart.

## Overheating (surchauffe)

Signature: temperature rising steadily while current, speed and vibration stay normal,
which points to a cooling or thermal problem rather than a mechanical load problem.
A single reading only reveals overheating once the temperature has clearly risen above
the healthy level; a rising trend over several seconds is the earliest indicator.
Causes: blocked ventilation or dirty cooling fins, broken fan, high ambient temperature,
excessive duty cycle, degraded winding insulation, poor electrical connections.
Actions: check the airflow path and clean the motor, verify the fan, measure the ambient
temperature, check thermal protection settings, measure winding insulation resistance,
tighten terminal connections, reduce the duty cycle until the root cause is fixed.

## Unbalance (desequilibre)

Signature: vibration RMS about 4 times the healthy level (about 0.10 g) at the rotation
frequency, with a slow beating of the vibration amplitude, while current and speed stay
close to normal. The radial (X and Y) accelerations are large and in quadrature.
Causes: rotor mass unbalance, damaged or dirty fan, loose or eccentric coupling or pulley,
loose mounting bolts, bent shaft.
Actions: check mounting bolts and the base, inspect the coupling and the fan for damage
or deposits, check shaft run-out, balance the rotor or the driven part, re-measure vibration.

## Overload (surcharge)

Signature: current about 5 times the healthy level (about 0.23 A), power about 2.8 W,
output speed about 20 % lower (about 101 RPM), temperature increasing gradually because
of copper losses (I²R). Vibration stays normal.
Causes: excessive mechanical load, jammed or poorly lubricated transmission, gearbox
damage, undersized motor for the application, blocked driven machine.
Actions: reduce the load, check that the driven machine turns freely, inspect and lubricate
the gearbox and transmission, verify the motor sizing (rated current and torque), set the
overcurrent protection correctly. Prolonged overload leads to overheating and insulation damage.

## Preventive maintenance checklist

1. Trend current, speed, temperature and vibration RMS every shift.
2. Inspect mounting bolts, couplings and cable connections every quarter.
3. Clean ventilation paths and cooling surfaces.
4. Lubricate bearings according to the manufacturer interval (do not over-grease).
5. Measure winding insulation resistance once a year.
6. Investigate any sustained deviation from the healthy reference values.

---

# Guide des défauts moteur — signatures capteurs et actions de maintenance

Ce guide est la base de connaissances par défaut de l'assistant de maintenance (RAG).
Les valeurs proviennent des enregistrements de référence `mesures_capteurs.csv`
(motoréducteur 12 V, codeur, sonde de température, accéléromètre 3 axes à 500 Hz).
Confirmez toujours avec la documentation du fabricant de votre moteur.

## Sécurité avant toute inspection

Arrêter le moteur et consigner l'alimentation avant toute intervention (consignation).
Attendre l'arrêt complet de l'arbre et le refroidissement du carter. Vérifier l'absence
de tension. Ne jamais inspecter roulements, accouplements ou bobinages moteur en marche.

## Moteur sain

Valeurs de référence en régime permanent : courant environ 0,046 A, puissance environ
0,55 W sous 12 V, vitesse de sortie environ 126 tr/min, vibration RMS environ 0,025 g,
température stable proche de l'ambiante (environ 25 °C). Surveiller les tendances : une
dérive lente du courant, de la température ou des vibrations est le premier signe de
dégradation. Routine conseillée : inspection visuelle mensuelle, contrôle trimestriel
des fixations et connexions, revue des tendances courant, température et vibrations.

## Usure des roulements

Signature : vibration RMS environ 1,8 fois le niveau sain (environ 0,045 g), composante
vibratoire dominante à deux fois la fréquence de rotation du moteur, courant environ
1,9 fois le niveau sain (couple de frottement supplémentaire) et vitesse environ 4 % plus
faible (environ 121 tr/min). Légère hausse de température due aux frottements.
Premiers signes d'usure des roulements : hausse des vibrations RMS, nouvelles composantes
hautes fréquences, bruit (grattement, grondement), courant à vide qui augmente lentement.
Actions : planifier un arrêt, contrôler le jeu des roulements, inspecter la lubrification
(graisse sèche, polluée ou en excès), vérifier l'alignement de l'arbre et la tension de
courroie ou d'accouplement, remplacer les deux roulements en cas de jeu, d'écaillage ou
de bruit, puis recontrôler les vibrations après redémarrage.

## Surchauffe

Signature : température qui monte régulièrement alors que courant, vitesse et vibrations
restent normaux, ce qui oriente vers un problème de refroidissement plutôt que de charge.
Une mesure isolée ne révèle la surchauffe qu'une fois la température nettement au-dessus
du niveau sain ; une tendance à la hausse sur quelques secondes est l'indicateur le plus précoce.
Causes : ventilation obstruée ou ailettes encrassées, ventilateur cassé, température
ambiante élevée, cycle de service excessif, isolation du bobinage dégradée, mauvaises connexions.
Actions : vérifier le circuit d'air et nettoyer le moteur, contrôler le ventilateur, mesurer
la température ambiante, vérifier les réglages de protection thermique, mesurer la
résistance d'isolement du bobinage, resserrer les bornes, réduire le cycle de service.

## Déséquilibre

Signature : vibration RMS environ 4 fois le niveau sain (environ 0,10 g) à la fréquence
de rotation, avec un battement lent de l'amplitude, courant et vitesse proches de la normale.
Les accélérations radiales (X et Y) sont fortes et en quadrature.
Causes : balourd du rotor, ventilateur endommagé ou encrassé, accouplement ou poulie
desserré ou excentré, fixations desserrées, arbre faussé.
Actions : contrôler les fixations et le socle, inspecter accouplement et ventilateur,
mesurer le faux-rond de l'arbre, équilibrer le rotor ou la partie entraînée, remesurer les vibrations.

## Surcharge

Signature : courant environ 5 fois le niveau sain (environ 0,23 A), puissance environ
2,8 W, vitesse environ 20 % plus faible (environ 101 tr/min), température qui augmente
progressivement à cause des pertes cuivre (RI²). Vibrations normales.
Causes : charge mécanique excessive, transmission bloquée ou mal lubrifiée, réducteur
endommagé, moteur sous-dimensionné, machine entraînée bloquée.
Actions : réduire la charge, vérifier que la machine entraînée tourne librement, inspecter
et lubrifier réducteur et transmission, vérifier le dimensionnement (courant et couple
nominaux), régler la protection contre les surintensités. Une surcharge prolongée mène à
la surchauffe et à la dégradation de l'isolation.

## Liste de maintenance préventive

1. Suivre courant, vitesse, température et vibration RMS à chaque poste.
2. Inspecter fixations, accouplements et connexions chaque trimestre.
3. Nettoyer les circuits de ventilation et les surfaces de refroidissement.
4. Lubrifier les roulements selon l'intervalle du fabricant (sans excès de graisse).
5. Mesurer la résistance d'isolement du bobinage une fois par an.
6. Analyser tout écart durable par rapport aux valeurs de référence du moteur sain.
