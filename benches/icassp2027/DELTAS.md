# DELTAS : bancs de la section 2 rejoues avec le code corrige

Code : branche `fix/a1-nonsquare-prefix` (commits a1 `0fc4fee`, non carre `735631a`, prefixe `60aadd6`), a partir de `ed0b7f2`.
Environnement : Python du venv de la machine (numpy/Pillow comme dans README), `python -B -I`, BLAS mono-fil, `nice 10`.
Images : 9 images (sous-ensemble de `manifests/images_713.csv`, SHA-256 verifies un par un) et 92 images (`manifests/images_92_redownloaded.csv`, 92 SHA-256 sur 92 identiques au manifeste).
Les originaux compares : `raw_shard*.jsonl` du banc 713 (sweep), `7a_raw/7b_ii_raw/7b_i_raw.jsonl` des mesures d'origine (hors depot) et `results/*_summary.json` (dans le depot).

## Commande

    PBC_BENCH_HOME=<out> PBC_IMGDIR=<92 images> python -B -I benches/icassp2027/scripts/sweep.py <9 images> <out>/sweep9.jsonl 0 1
    ... m7a.py ; m7b.py ii ; m7b.py i

## Sortie de la comparaison (enregistrement par enregistrement, hors champs de temps)

```
sweep 9 images (216x... enregistrements): nouveau=216 original=216 enregistrements identiques hors temps=True
  M1: crops 72/72  (gt, retrouvees, vertes hors gt, extra, conflits) nouveau=(516, 516, 0, 0, 0) original=(516, 516, 0, 0, 0)
  M2: crops 72/72  (gt, retrouvees, vertes hors gt, extra, conflits) nouveau=(1, 1, 0, 0, 0) original=(1, 1, 0, 0, 0)
  M2b: crops 72/72  (gt, retrouvees, vertes hors gt, extra, conflits) nouveau=(81, 81, 0, 0, 0) original=(81, 81, 0, 0, 0)
7a_raw: nouveau=3840 original=3840 enregistrements identiques hors temps=True
  resume publie vs nouveau, cles differentes (hors temps): aucune
7b_ii_raw: nouveau=2376 original=2376 enregistrements identiques hors temps=True
  resume publie vs nouveau, cles differentes (hors temps): aucune
7b_i_raw: nouveau=18598 original=18598 enregistrements identiques hors temps=True
  resume publie vs nouveau, cles differentes (hors temps): aucune
```

Lecture : aucun enregistrement ne differe de l'original, hors temps. Aucun chiffre ne se degrade ni ne s'ameliore sur ces bancs
(ils ne contiennent ni alteration, ni tuile non carree isolee, ni recadrage dont le bas coupe une tuile de bord dont le contenu depasse tile_h).

## Une degradation rencontree et corrigee en cours de route (rapportee telle quelle)

Une premiere version du correctif A1 (RED/YELLOW l'emporte sur tous les candidats) a donne, sur `m7b.py ii`:
found 7442 / 7445 (au lieu de 7445), found_edge 126 / 129, 3 tuiles de bord GREEN devenues YELLOW
(`missed_status: {"YELLOW": 3}`, images pets_cls11@257x300, coco_03_outdoor_scene@385x385, coco_03_outdoor_scene@769x513).
Cause : un rectangle plus haut lit aussi le premier bloc de la rangee de tuiles du dessous (bloc valide d'une autre tuile) -> faux YELLOW.
Correction : ces blocs a CRC valide qui revendiquent une autre tuile, au-dela du plus court rectangle du groupe, sont coupes
(`_trim_foreign`; les blocs RED ne le sont jamais). Test : `test_a1_taller_candidate_does_not_colour_tile_with_next_row_blocks`
(echoue sans la coupe : verifie). La seconde execution, ci-dessus, est identique a l'original.
Sorties de la premiere execution conservees : `home/out_run1_avec_regression/` (hors depot, scratchpad).
Une autre version intermediaire donnait un faux RED sur une tuile de bord intacte (1030x768, tuile (7,4)) : un candidat de largeur fausse
lisait RED par desalignement ; les hypotheses de geometrie sont maintenant departagees d'abord sur les blocs CRC-valides.

## Non rejoue
- Banc 713 complet (5 704 recadrages par plage) : seuls 9 images / 216 recadrages rejoues, comme demande au minimum.
- `m7b.py` familles iii a vi, mesures 8 et chronometrage : non rejoues.
- Les temps ne sont pas compares (machine partagee).
