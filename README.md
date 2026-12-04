# 💄 Virtual Makeup Assistant — Sujet 6 : Landmark Tracking

Application de maquillage virtuel en temps réel (webcam ou vidéo locale). Les effets sont ancrés sur les
468 landmarks de **MediaPipe Face Mesh** : ils suivent le visage, ses rotations et ses expressions.

**Stack** : Python · OpenCV · MediaPipe Face Mesh · NumPy · Streamlit · Pillow

---

## 1. Installation et lancement

Prérequis : Python 3.10 – 3.12 (recommandé), une webcam pour le mode live.

```bash
cd virtual-makeup-assistant
python -m venv .venv
# Windows : .venv\Scripts\activate        macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_model.py     # facultatif : pré-télécharge le modèle MediaPipe (voir §3)
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`. Pour les tests automatiques : `python -m pytest tests -q`.

> Le tout premier lancement peut télécharger un modèle (~4 Mo) si votre version de MediaPipe est récente.
> Sans connexion : téléchargez `face_landmarker.task` (URL dans `src/face_landmarks.py`) et placez-le dans `assets/models/`.

### Utilisation

1. **Makeup Studio** → *Start Camera* (ou source « Vidéo locale » dans la barre latérale).
2. Choisissez une catégorie, touchez une teinte : l'effet est appliqué immédiatement ; réglez l'intensité.
3. *Before / After* (rideau ou côte à côte), *Capture Photo*, *Reset Makeup*, *Random Look*, *Clear All*, *Save My Look*.
4. **Complete Looks** : 6 looks prédéfinis. **My Looks** : looks sauvegardés, favoris, galerie des photos.

### Démonstration sur vidéo inédite (exigence du cahier des charges)

*Studio → source « Vidéo locale »* : chargez n'importe quelle vidéo (aucun code à modifier, aucun entraînement).
L'expander **« Analyse de performance »** traite toute la vidéo avec le look courant, exporte la vidéo maquillée et
produit un rapport JSON. Équivalent en ligne de commande :

```bash
python scripts/evaluate_video.py ma_video.mp4 --look "Soft Glam"
python scripts/evaluate_video.py ma_video.mp4 --look "Soft Glam" --no-smoothing   # pour comparer l'effet du lissage
```

---

## 2. Architecture

```
virtual-makeup-assistant/
├── app.py                      # accueil + diagnostic technique
├── pages/
│   ├── 1_Makeup_Studio.py      # webcam / vidéo, collection, Before/After, capture, analyse vidéo
│   ├── 2_Complete_Looks.py     # 6 looks prédéfinis
│   └── 3_My_Looks.py           # looks sauvegardés, favoris, photos
├── src/
│   ├── face_landmarks.py       # MediaPipe (2 backends) + filtre One-Euro + maintien du visage
│   ├── face_regions.py         # indices des landmarks par zone + primitives de masques
│   ├── face_detection.py       # analyse géométrique : taille, roulis, visibilité des joues, pose
│   ├── makeup_effects.py       # un algorithme par catégorie de maquillage
│   ├── makeup_engine.py        # configuration, orchestration, transitions animées
│   ├── looks.py                # palettes, looks prédéfinis, look aléatoire, sauvegarde JSON
│   ├── video_processor.py      # sources webcam/vidéo, pipeline, Before/After, export + rapport
│   ├── ui_components.py        # composants Streamlit partagés
│   └── utils.py
├── assets/styles.css           # direction artistique (rose poudré, nude, champagne…)
├── saved_looks/  captures/  exports/
├── scripts/                    # download_model.py, evaluate_video.py
└── tests/                      # 51 tests (pytest)
```

Pipeline par frame :

```
frame BGR ─► (miroir) ─► image réduite (≤480 px) ─► MediaPipe Face Mesh ─► 478 landmarks normalisés
          ─► filtre One-Euro (anti-tremblement) ─► landmarks en pixels ─► analyse du visage (FaceInfo)
          ─► masques polygonaux par zone (ROI uniquement) ─► effets (LAB) ─► image maquillée ─► affichage
```

Choix techniques :

* **Détection sur image réduite** : MediaPipe travaille sur ≤ 480 px de côté ; les landmarks, normalisés, sont remis à l'échelle de l'image pleine résolution. Gain de vitesse sans perte de précision d'affichage.
* **Traitement en ROI** : chaque effet ne calcule que sur la boîte englobante de sa zone (pas de traitement plein cadre). Le blush calcule son dégradé à 1/4 de résolution.
* **Aucune copie ni calcul sans effet actif ou sans visage** : l'image d'entrée est renvoyée telle quelle.
* **Un effet qui échoue n'arrête jamais le flux** : l'erreur est consignée (`engine.errors`), les autres effets continuent.

---

## 3. MediaPipe Face Mesh et landmarks

Face Mesh est un réseau léger (BlazeFace pour trouver le visage, puis un second réseau de régression) qui prédit
**468 points 3D** du visage (478 avec les points d'iris), en temps réel sur CPU. Chaque point a un **indice fixe** :
l'indice 13 est toujours le milieu de la lèvre supérieure, 33 le coin externe de l'œil droit, etc. C'est ce qui permet de
définir des **régions par listes d'indices** (`face_regions.py`) : lèvres (contours externe et interne), yeux (paupières
sup./inf.), sourcils, ovale du visage, ancres des joues. Comme les indices sont stables d'une frame à l'autre, un
polygone construit sur ces points « colle » au visage quand il bouge, tourne ou change d'expression.

Deux modes d'exécution sont gérés automatiquement :

| Version de MediaPipe | API utilisée | Remarque |
|---|---|---|
| ≤ ~0.10.21 | `mp.solutions.face_mesh` (legacy) | tracking interne entre frames |
| versions récentes | `mp.tasks.vision.FaceLandmarker` (mode VIDEO) | modèle `face_landmarker.task` téléchargé automatiquement |

### Stabilité du tracking (`face_landmarks.py`)

* **Filtre One-Euro** sur les 478 points : coupure basse quand le visage est immobile (supprime le tremblement),
  coupure haute quand il bouge vite (pas d'effet de traînée). Réglable dans l'interface (*Réactive / Équilibrée / Très stable*).
* **Maintien du visage** pendant 6 frames si la détection échoue ponctuellement (clignement, flou) : pas de clignotement des effets.
* **Détection de saut** (nouveau visage, reprise après perte) : le lissage est réinitialisé pour éviter de « glisser » depuis l'ancienne position.
* **Visibilité des joues** : quand la tête tourne, la joue côté « fuyant » s'atténue automatiquement (blush) au lieu de déborder hors du visage.

---

## 4. Algorithmes de maquillage (`makeup_effects.py`)

Principe commun : masque polygonal sub-pixel (anti-aliasé) → flou gaussien proportionnel à la taille du visage → application
dans l'espace **LAB** : on remplace la chrominance (a, b) mais on conserve une grande partie de la luminance d'origine, donc
les textures, reflets et ombres restent visibles (pas d'effet « peinture plate »).

| Catégorie | Méthode |
|---|---|
| **Lipstick** | contour externe des lèvres moins l'ouverture de la bouche (dents jamais teintées), bords adoucis ; option « brillant » = petit reflet elliptique. |
| **Blush** | ellipse gaussienne par joue, orientée vers la tempe et suivant le roulis de la tête, pic normalisé, limitée à l'ovale du visage, atténuée selon la visibilité de la joue. |
| **Eyeshadow** | région entre la paupière supérieure et le sourcil (interpolée point à point, donc robuste aux rotations), œil exclu ; deux tons : teinte de base + pli plus foncé. |
| **Eyeliner** | bande épaisse le long de la paupière supérieure (plus épaisse côté externe), « wing » optionnel, ligne basse optionnelle. |
| **Eyebrows** | polygone du sourcil recoloré en LAB avec forte conservation de la luminance (les poils restent visibles). |
| **Foundation** | filtre bilatéral (préserve les contours) à demi-résolution + légère uniformisation du teint ; yeux, sourcils et lèvres exclus ; « Teint naturel » mesure la couleur de peau et ne change pas le teint. |
| **Mascara** | cils synthétiques tracés depuis la ligne des paupières (22 par œil, plus longs côté externe) ; disparaissent quand l'œil se ferme. |

**Transitions** : chaque produit apparaît/disparaît en fondu (~0,45 s) : c'est l'« animation d'application » côté vision, complétée par les animations CSS de l'interface.

---

## 5. Tests et ce qui a réellement été vérifié

`python -m pytest tests -q` → **51 tests**. Ils utilisent un **visage synthétique** (image + landmarks cohérents,
`tests/synthetic_face.py`) et un **backend de landmarks simulé** : ils valident la logique du moteur, du lissage, du
positionnement et de l'interface, **pas la précision de MediaPipe lui-même**.

Vérifié automatiquement :
* chaque effet modifie uniquement sa zone (le fond ne change jamais) ; intensité 0 = image inchangée, monotone en intensité ;
* toutes les couleurs de toutes les palettes et les 6 looks se rendent sans erreur ; géométries extrêmes (visage hors cadre, très petit, incliné de 75°/-120°) sans exception ;
* **positionnement pendant le mouvement** : sur une trajectoire simulée (translation ±90 px, roulis ±25°, zoom), le barycentre du rouge à lèvres reste à moins de 3 px du barycentre des lèvres (mesuré : 1,5 px max) ;
* lissage One-Euro : tremblement réduit de ~45 % sur le mouvement simulé, retard de suivi < 8 px ; période de grâce et reprise après perte ;
* robustesse luminosité (×0,25 à ×1,6) et 3 teints de peau ; la foundation « auto » ne change pas le teint moyen ;
* pipeline vidéo de bout en bout (lecture → traitement → export MP4 → rapport) ; sauvegarde/lecture/favoris des looks ;
* **interface** : exécution des 3 pages et de la boucle temps réel avec un faux module `streamlit` (détecte les erreurs de code, pas le rendu).

**À vérifier sur votre machine avant la soutenance** (non faisable dans l'environnement de développement : pas de webcam,
pas de modèle MediaPipe téléchargeable, Streamlit non installé) :
1. `streamlit run app.py` : rendu visuel réel, palettes cliquables, animations ;
2. détection MediaPipe réelle sur webcam et sur vos vidéos ;
3. réglage fin des positions (cils, eyeshadow, blush) sur de vrais visages.

### Performances (mesures indicatives)

Moteur de maquillage seul, look complet (7 effets), visage de ~225 px de large, 2 cœurs CPU de test : **≈ 9-10 ms/frame**
(≈ 100 fps théoriques hors MediaPipe). Répartition typique : foundation 5-7 ms, blush ~2 ms, yeux 1-2 ms chacun, lèvres < 1 ms.
La latence totale dépendra surtout de MediaPipe et de la webcam : mesurez-la avec `scripts/evaluate_video.py` ou le panneau de
statistiques du Studio (FPS, latence totale / tracking / maquillage, taux de détection).

---

## 6. Limites connues et robustesse (pour l'analyse du rapport)

* **Cils (mascara)** : pas de segmentation des cils réels ; cils synthétiques tracés depuis la paupière. Rendu crédible de face, moins convaincant en profil ou avec des cils déjà très marqués.
* **Rotations fortes** (> ~45° de yaw) : MediaPipe devient moins précis et une partie des zones est cachée ; le blush est atténué côté fuyant, mais les autres effets peuvent se décaler.
* **Occlusions** (main, cheveux, lunettes) : les landmarks occultés sont « devinés » par le réseau ; le maquillage peut recouvrir l'objet.
* **Éclairage** : très faible lumière ou contre-jour dégradent la détection ; les effets LAB s'adaptent à la luminance mais la foundation (filtre bilatéral) peut amplifier le bruit capteur.
* **Un seul visage** est traité (`num_faces=1`).
* **Streamlit** relance le script à chaque interaction : la boucle vidéo redémarre instantanément, mais un très léger saccade est possible lors d'un clic.
* **Maquillage sur peau très texturée / barbe** : le lissage de la foundation est volontairement doux pour ne pas déformer les traits.
* L'estimation de pose (yaw/pitch/roll) est **indicative** (modèle 3D générique, caméra supposée).

## 7. Dépannage

| Symptôme | Piste |
|---|---|
| « Aucune webcam accessible » | autres apps utilisant la caméra ? autorisation caméra du terminal ? essayer l'index 1 dans la barre latérale |
| Erreur au chargement du tracking | MediaPipe non installé, ou modèle absent hors ligne (voir §1) |
| Image saccadée | baisser la « Résolution d'analyse » à 320 px, fermer les applications lourdes |
| Boutons sans couleur | utiliser Streamlit ≥ 1.40 |
