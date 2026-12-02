# Full model: example plans and responses (fitted stroke model)


## csl_match_3 (actual stroke: breast; coaches' entrants Daniel Li & Evangelos Efrai NTOUMAS)

P(stroke | team wins the relay): Auburn free 0.60, back 0.06, breast 0.13, fly 0.22; California free 0.08, back 0.47, breast 0.21, fly 0.25; Ohio State free 0.25, back 0.30, breast 0.16, fly 0.29; Stanford free 0.17, back 0.24, breast 0.46, fly 0.12


### 1 Coaches

- Individual: 200 Back Ekk & Wiener; 200 Breast Li & NTOUMAS; 500 Free McFadden & Liu; 200 Fly Holmes & Stanislaus; 100 IM Harrington & Wiener; 100 Back Ekk & Liu; 100 Free Sørensen & Foucu; 200 IM Ekk & Zhao; 100 Breast Li & NTOUMAS; 50 Free Tan & Harrington; 100 Fly Holmes & Stanislaus; 200 Free McFadden & Sørensen
- 4x50 Free Relay: A Harrington - Tan - Kravchenko - Foucu; B Wiener - Zhao - Sørensen - McFadden
- Super Skins (back-breast-fly-free): A Ekk - Li - Harrington - Tan; B Wiener - NTOUMAS - Holmes - Foucu

### 4 MCTS (full)

- Individual: 200 Back Ekk & Liu; 200 Breast Li & NTOUMAS; 500 Free Ekk & Sørensen; 200 Fly Holmes & McFadden; 100 IM Holmes & Wiener; 100 Back Ekk & Wiener; 100 Free McFadden & Sørensen; 200 IM Zhao & Wiener; 100 Breast Li & NTOUMAS; 50 Free Harrington & Tan; 100 Fly Holmes & Tan; 200 Free McFadden & Sørensen
- 4x50 Free Relay: A Tan - Foucu - Kravchenko - Harrington; B Wiener - Zhao - Li - Sørensen
- Super Skins (back-breast-fly-free): A Wiener - Li - Harrington - Tan; B Ekk - NTOUMAS - Sørensen - Foucu
- If free: Skins Harrington & Tan; sub Stanislaus for Tan in 100 Fly
- If back: Skins Harrington & Ekk; sub Stanislaus for Harrington on Super Skins A (fly); sub Harrington for Ekk on Super Skins B (back)
- If breast: Skins NTOUMAS & Li; no subs
- If fly: Skins Tan & Stanislaus; sub Stanislaus for Tan in 100 Fly

### 2 Coaches' lineup + best response

- If free: Skins Harrington & Tan; no subs
- If back: Skins Harrington & Ekk; sub Wiener for Ekk in 200 IM
- If breast: Skins Li & NTOUMAS; no subs
- If fly: Skins Tan & Harrington; no subs

## csl_match_5 (actual stroke: free; coaches' entrants Jonathan Tan & Nathan Foucu)

P(stroke | team wins the relay): California free 0.11, back 0.16, breast 0.57, fly 0.16; Indiana free 0.07, back 0.71, breast 0.08, fly 0.13; NC State free 0.59, back 0.04, breast 0.02, fly 0.35; Stanford free 0.16, back 0.16, breast 0.59, fly 0.09


### 1 Coaches

- Individual: 200 Back Ekk & Wiener; 200 Breast Li & NTOUMAS; 500 Free McFadden & Carvalho; 200 Fly Holmes & Stanislaus; 100 IM Wiener & Harrington; 100 Back Harland & Ekk; 100 Free Sørensen & McFadden; 200 IM Ekk & Carvalho; 100 Breast Li & NTOUMAS; 50 Free Tan & Harrington; 100 Fly Holmes & Sørensen; 200 Free McFadden & Zhao
- 4x50 Free Relay: A Harrington - Tan - Foucu - Sørensen; B Harland - Wiener - Zhao - McFadden
- Super Skins (back-breast-fly-free): A Ekk - Li - Harrington - Foucu; B Harland - NTOUMAS - Zhao - Sørensen

### 4 MCTS (full)

- Individual: 200 Back Carvalho & Ekk; 200 Breast Li & NTOUMAS; 500 Free Ekk & Sørensen; 200 Fly Holmes & McFadden; 100 IM Wiener & Sørensen; 100 Back Ekk & Harland; 100 Free McFadden & Foucu; 200 IM Li & Wiener; 100 Breast Li & NTOUMAS; 50 Free Harrington & Tan; 100 Fly Holmes & Tan; 200 Free McFadden & Zhao
- 4x50 Free Relay: A Harrington - McFadden - Wiener - Tan; B Li - Sørensen - Stanislaus - Zhao
- Super Skins (back-breast-fly-free): A Harland - Li - Harrington - McFadden; B Carvalho - NTOUMAS - Holmes - Tan
- If free: Skins Tan & Harrington; sub Sørensen for Tan in 100 Fly
- If back: Skins Harrington & Carvalho; sub Sørensen for Harrington on Super Skins A (fly); sub Harrington for Carvalho on Super Skins B (back)
- If breast: Skins Li & NTOUMAS; sub Zhao for Li in 200 IM; sub Wiener for NTOUMAS in 100 Breast
- If fly: Skins Harrington & Tan; sub Sørensen for Tan in 100 Fly

### 2 Coaches' lineup + best response

- If free: Skins Tan & Zhao; sub Holmes for Zhao on Super Skins B (fly)
- If back: Skins Harrington & Harland; sub Tan for Harrington on Super Skins A (fly); sub Harrington for Harland on Super Skins B (back)
- If breast: Skins Li & NTOUMAS; sub Wiener for Li in 100 Breast
- If fly: Skins Tan & Sørensen; sub Tan for Sørensen on Super Skins B (free)

## csl_wild_card (actual stroke: back; coaches' entrants Davi Carvalho & Ethan Ekk)

P(stroke | team wins the relay): California free 0.16, back 0.05, breast 0.58, fly 0.21; Indiana free 0.06, back 0.79, breast 0.07, fly 0.07; Louisville free 0.37, back 0.05, breast 0.03, fly 0.54; Stanford free 0.17, back 0.30, breast 0.45, fly 0.08


### 1 Coaches

- Individual: 200 Back Carvalho & Harland; 200 Breast NTOUMAS & Li; 500 Free Ekk & Sørensen; 200 Fly Holmes & McFadden; 100 IM Wiener & Sørensen; 100 Back Harland & Carvalho; 100 Free Foucu & Kravchenko; 200 IM Holmes & Wiener; 100 Breast NTOUMAS & Mueller; 50 Free Tan & Sørensen; 100 Fly Harrington & Carvalho; 200 Free Ekk & Foucu
- 4x50 Free Relay: A Harrington - Tan - Kravchenko - Foucu; B Wiener - Harland - Mueller - Ekk
- Super Skins (back-breast-fly-free): A Ekk - Li - Harrington - McFadden; B Harland - Mueller - Tan - Kravchenko

### 4 MCTS (full)

- Individual: 200 Back McFadden & Wiener; 200 Breast Li & NTOUMAS; 500 Free Ekk & Sørensen; 200 Fly Holmes & McFadden; 100 IM Harrington & Wiener; 100 Back Ekk & Harland; 100 Free Tan & Foucu; 200 IM Ekk & Wiener; 100 Breast Li & NTOUMAS; 50 Free Harrington & Tan; 100 Fly Holmes & Tan; 200 Free McFadden & Sørensen
- 4x50 Free Relay: A Harrington - Kravchenko - Harland - Tan; B Li - Sørensen - Mueller - Wiener
- Super Skins (back-breast-fly-free): A Carvalho - Li - Holmes - Tan; B Harland - NTOUMAS - Harrington - Kravchenko
- If free: Skins Tan & Kravchenko; no subs
- If back: Skins Harrington & Carvalho; sub Kravchenko for Harrington in 50 Free
- If breast: Skins Li & NTOUMAS; sub Mueller for NTOUMAS in 100 Breast
- If fly: Skins Harrington & Holmes; sub Kravchenko for Harrington in 50 Free

### 2 Coaches' lineup + best response

- If free: Skins Tan & Harrington; sub Holmes for Tan on Super Skins B (fly); sub Tan for Harrington in 100 Fly
- If back: Skins Harrington & Harland; sub Tan for Harrington in 100 Fly
- If breast: Skins Li & Mueller; sub NTOUMAS for Mueller on Super Skins B (breast)
- If fly: Skins Harrington & Tan; sub Holmes for Tan on Super Skins B (fly); sub Tan for Harrington in 100 Fly
