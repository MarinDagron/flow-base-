# Rapport — LaTeX

Reprend l'identité visuelle des deux cours (`marches-electricite-europe-cours.pdf`
et `frontieres-flowbased-capacites-cours.pdf`) : couverture navy avec frise des
horizons, bandeaux de partie, tableaux à en-tête navy, encadrés teal et orange.

## Compiler

```bash
cd report
latexmk -xelatex rapport.tex     # ou : xelatex rapport.tex (deux fois)
```

**XeLaTeX est obligatoire** — `fontspec` charge des polices système.

Deux passes sont nécessaires : les tableaux sont en `xltabular` (sécables), et
`longtable` a besoin d'un second passage pour stabiliser les largeurs de
colonnes.

## Polices

Georgia (serif, titres) et Segoe UI (sans, corps) — présentes par défaut sous
Windows. Sur un autre système, remplacer `\fbSerifName` et `\fbSansName` en tête
de `fbstyle.sty` par une serif et une sans disponibles ; le reste du style est
inchangé.

## Structure

| Fichier | Rôle |
|---|---|
| `fbstyle.sty` | Identité visuelle : palette, polices, bandeaux, encadrés, tableaux, couverture |
| `rapport.tex` | Le document : couverture + Partie I |

## Écrire une nouvelle partie

```latex
\fbpart{2}{Partie II}{Le pipeline}{Chapeau en italique sous le bandeau.}
```

Le **premier argument est le numéro de partie**, et il sert aussi à numéroter
les sections (`\section` devient 1.1, 1.2… en partie I, 2.1, 2.2… en partie II).
Les renvois du type « § 1.3 » dans le texte en dépendent : si ce numéro ne
correspond pas au bandeau, les renvois deviennent faux silencieusement.

Les `\subsection` et `\subsubsection` ne sont **pas** numérotées (`secnumdepth`
est à 1), conformément aux cours.

## Éléments disponibles

```latex
\begin{fbnote}{Titre}   ... \end{fbnote}    % encadré teal — clé de lecture
\begin{fbwarn}{Titre}   ... \end{fbwarn}    % encadré orange — point de vigilance
\fbcaption{Tableau 1 — ...}                  % légende italique teal
```

Pour un tableau, **`\fbheadrow` doit précéder la ligne d'en-tête** :

```latex
\begin{xltabular}{\linewidth}{L{2.5cm} Y}
\toprule
\fbheadrow
\fbheadcell{Colonne} & \fbheadcell{Description} \\
\midrule
\endhead
\fblabel{libellé} & texte \\
\bottomrule
\end{xltabular}
```

`\fbheadcell` ne pose que la couleur du texte (blanc). Sans `\fbheadrow`, le
fond navy manque et l'en-tête est **blanc sur blanc, donc invisible** — l'erreur
a été commise puis corrigée, elle ne produit aucun avertissement à la
compilation.

## Deux pièges rencontrés

- **`text width` dans un nœud TikZ** comprime fortement les espaces inter-mots
  (le titre sortait en « Lesdonnées duprojet ») et coupe les mots. La
  couverture utilise donc un `\parbox` dans un nœud sans `text width`.
- **`\euro` n'est pas défini** par défaut. Avec XeLaTeX et des polices système,
  écrire le caractère € directement.
