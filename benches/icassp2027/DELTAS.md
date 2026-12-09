# DELTAS : bancs de la section 2 rejoues avec le code corrige

Code : branche `fix/a1-nonsquare-prefix` a partir de `ed0b7f2` (voir `git log` pour les commits ; ce fichier decrit l'etat apres le tour de revue).
Images : 9 images (sous-ensemble de `manifests/images_713.csv`) et 92 images (`manifests/images_92_redownloaded.csv`) ; SHA-256 verifies un par un, tous conformes.
Compare : `raw_shard*.jsonl` du banc 713 (hors depot), `7a_raw/7b_ii_raw/7b_i_raw.jsonl` d'origine (hors depot), `results/*_summary.json` (depot).

## 1. Ce que ces bancs montrent, et ne montrent pas

    PBC_BENCH_HOME=<out> PBC_IMGDIR=<92 images> python -B -I benches/icassp2027/scripts/sweep.py <9 images> <out>/sweep9.jsonl 0 1
    ... m7a.py ; m7b.py ii ; m7b.py i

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

Prouve : sur ces quatre bancs, chaque enregistrement est identique a l'original hors champs de temps.
**Ne prouve pas** que les correctifs fonctionnent : ces bancs ne contiennent aucune alteration, et leurs enregistrements
(`lib2.measure`) ne portent aucun des nouveaux champs (`divergent`, `incomplete`, `height_unverified`). Ils ne mesurent donc ni A1,
ni les tuiles non carrees, ni le marquage des prefixes (les 25 et 34 GREEN tronques `extra_trunc` n'y sont pas re-evalues).
Ils montrent seulement l'absence de regression sur leur propre distribution de recadrages, qui ne couvre pas tout (voir 2).
Les correctifs A1, B2, tuiles non carrees et marquage des prefixes ne sont verifies que par `tests/test_scan_verify_fixes.py` (images synthetiques).
Le balayage de la section 2 ne contient que des images intactes : il montre l'absence de faux RED sur sa distribution, pas que ces correctifs fonctionnent.

## 2. Balayage d'images intactes (regression B1 de la revue)

La revue a montre qu'un premier jeu de correctifs produisait des RED sur images intactes (512x450 non recadree :
ancien {GREEN:16}, nouveau {GREEN:12, RED:4} ; 3/60 images naturelles avec RED contre 0/60 avant). Cause : le rectangle
"jusqu'au bas du recadrage" etait essaye pour toute rangee de tuiles et lisait les tuiles du dessous, mal alignees.
Correction : un rectangle plus haut que la tuile nominale n'est essaye que pour la derniere rangee vue (`ty == ty_max`) et d'au plus `ty` lignes
de plus (le reste de `compute_grid` est < nombre de rangees).

Balayage (script `intact_sweep.py`, graine 2026, hors depot) : 101 images (92 + 9), 2 tailles chacune, 4 recadrages sans alteration
(complet, "top", "bottom", interieur 40-70 %) = 800 cas. **Seul l'interieur coupe le bas de l'image** : "top" et "bottom" gardent tous deux
le bord bas (`enc[y:, x:]`). Les 800 cas couvrent donc peu de coupes basses, qui sont justement le cas ou le garde de hauteur travaille.
(La seconde revue a fait 3 168 coupes basses supplementaires sans changer la conclusion ; je ne les ai pas rejouees moi-meme.), ancien code (`ed0b7f2`) contre code final :

```
old_code cases 800 images 101 cases with non-GREEN tile on intact: 2
   ['pets_cls14.png', 311, 390, 'top', 0, 16, {'YELLOW': 2}]
   ['pets_cls14.png', 311, 390, 'bottom', 43, 38, {'YELLOW': 1}]
wt-correctifs cases 800 images 101 cases with non-GREEN tile on intact: 2
   (memes deux cas)
cas avec RED : ancien 0, nouveau 0 ; seul ecart de verdict : coco_44_random.png 568x263 interieur : ancien {} (aucune tuile), nouveau {GREEN:1}
```

0 nouveau RED. Les 2 YELLOW (pets_cls14) existent aussi dans l'ancien code : non analyses ici.
Scripts de la revue rejoues sur le code final : `intact_uncropped.py` (512x450 : GREEN:16 et 12, comme l'ancien), `fuzz_natural.py` (60 cas : 0 non-GREEN).
`fuzz_intact.py` (120 images de bruit) : 4 cas RED sur intact (indices 16, 34, 38, 93), **identiques a l'ancien code** (remarque R1 de la revue : anterieur aux correctifs, cause non analysee).

## 3. Limites connues (a ne pas masquer)

- **R1, anterieur et NON corrige** : sur images intactes, faux RED (et faux YELLOW) quand la coupe de droite laisse environ 85 px d'une colonne,
  juste sous la largeur d'un bloc (86 px). Mesure de la seconde revue : 18 cas sur 595 coupes a e=85, plus 2 cas interieurs ; exemple
  `0006_...N001.dng.png@573x338, coupe droite e=85 -> (3,0),(3,1),(3,2) RED`. Identique dans l'ancien code (`ed0b7f2`) : ce n'est pas une regression
  de cette branche, mais "jamais un faux RED" n'est pas atteint par scan_verify en general. Cause non analysee. Mon `fuzz_intact.py` (images de bruit)
  retrouve 4 cas RED sur intact, identiques avant/apres.
- A1 est plus etroit qu'annonce : l'alteration des lignes de reste d'une tuile de bord est lue RED seulement si le rectangle complet est essaye
  (derniere rangee, au plus `ty` lignes de reste) ; un prefixe qui s'arrete pile au bord du recadrage n'est pas distinguable d'une tuile complete.
- Le contournement B2 (bloc valide de la tuile voisine recopie au debut des lignes de reste, puis alteration) etait masque par la coupe
  `_trim_foreign` : cette coupe est **supprimee** ; le contournement donne maintenant YELLOW/RED comme le verificateur aligne (test).
  Le garde de hauteur (`ty == ty_max` ET au plus `ty` lignes de plus) empeche le rectangle de lire la rangee du dessous **tant que cette rangee a une ancre
  lisible** (elle fixe alors `ty_max`). Chaque moitie du garde a son propre test (`test_k1_*`), verifie par mutation.
- Rangee coupee sans aucune ancre lisible : le rectangle de derniere rangee peut en lire une partie desalignee (faux RED possible).
  Ce cas n'est **ni observe ni exclu** : les 800 cas coupent rarement le bas, et le test synthetique (`test_k1_guard_half_extra_rows_le_ty`)
  n'en couvre que la forme ou les blocs ont ete endommages a la main. Le borne de reste suppose moins de 255 rangees/colonnes.
- Tuiles non carrees, une seule rangee visible : hauteur non mesuree (`height_unverified`), verdict = pire des candidats (hauteur carree, jusqu'au bas du recadrage) ;
  le chemin "NO VERDICT" a ete **supprime** (il remplacait un vrai RED). Un GREEN peut couvrir un prefixe : `incomplete` n'est pas rempli ici en pratique,
  car le rectangle choisi atteint le bas du recadrage (aucune ligne en dessous pour la preuve (b)) ; l'appel existe mais ne peut rien prouver. Le resume le dit.
- Non rejoue : banc 713 complet ; `m7b.py` familles iii a vi ; mesure 8 ; chronometrage. Temps non compares.
