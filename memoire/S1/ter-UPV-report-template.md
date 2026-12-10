---
title: "Prédiction d'intervalles de redshift à partir de l'espace latent d'un CNN avec un réseau de Choquet"
author:
- 'Gabriel Estévez Meyer, '
- 'Anthony Miranda, '
- Donia Alfonsi.
date: "10/12/2026"
output:
  pdf_document:
    fig_caption: yes
    keep_md: yes
    keep_tex: yes
    md_extensions: +raw_attribute
    number_sections: yes
    pandoc_args:
    - --top-level-division="chapter"
    - --bibliography="references.bib"
    template: template.tex
    toc: yes
    toc_depth: 1
  html_document:
    df_print: paged
    toc: yes
    toc_depth: '2'
  word_document:
    fig_caption: yes
    number_sections: yes
    pandoc_args: 
    - --top-level-division="chapter"
    - --to="odt+native_numbering"
    toc: yes
    toc_depth: '2'
toc-title: "Table des matières"
bibliography: references.bib
coursecode: TV15MI-TV25MI
csl: iso690-author-date-fr-no-abstract.csl
Acknowledgements:
- Nos plus sincères remerciements vont à notre encadrant pédagogique pour les conseils
  avisés sur notre travail.
- Nous remercions aussi Marie Treyer pour sont aide.
biblio-style: elsarticle-harv
session: 2026
team: 5
Abstract: L'image ci-dessous vous donne quelques conseils pour rédiger un bon résumné.\par  \bigskip
  ![](good-abstract.png){width=10cm height=10cm}
---




# Introduction {.label:s-intro}

## Contenu d'une introduction

Une bonne introduction débute par une présentation du contexte, avant de définir votre ou vos questions de recherche. Il peut être bon d'afficher votre question de recherche en gras, séparée du reste du texte, comme ceci: 

\bigskip

\centering

**Quelles sont les facteurs influençant la variabilité de la demande en électricité et comment cette variabilité varie t-elle en fonction de ces facteurs?**

\bigskip

\justifying

Il est important de motiver l'importance de ces questions, et leur actualité. Vous pouvez également expliquer quelles données vous pensez utiliser et 
en quoi elles peuvent permettre d'apporter des éléments de réponses aux questions posées.


## Quelques détails techniques

R Markdown (https://bookdown.org/yihui/rmarkdown-cookbook/) est un langage permettant d'étendre le langage de balisage Markdown (https://github.com/adam-p/markdown-here/wiki/Markdown-Cheatsheet).

Le template R Markdown utilisé pour créer le document que vous êtes entrain de lire peut être utilisé, via le logiciel RStudio, pour créer un rapport (e.g., le rapport de TER). 

Le code source de ce template (i.e., le fichier `Rmd`) présente quelques exemples de la syntaxe à utiliser. La «compilation» (i.e., «Kniter») du `Rmd` permet de créer soit un fichier PDF, soit un fichier Word, soit un fichier HTML (le PDF étant celui pour lequel les choses se passent le mieux).

Vous pouvez incorporer des _chunks_ R [@R ; @Lafaye2013] et Python qui seront exécutés à la volée. Vous pouvez inclure des commandes \LaTeX. 

\bigskip

Avant de soumettre la dernière version de votre rapport, vous devriez sans doute utiliser le logiciel Overleaf (https://overleaf.com) pour collaborer avec les autres membres de votre équipe directement sur la version \LaTeX\ de ce document (qui est un sous-produit créé quand vous cliquer sur Knit depuis RStudio).

\bigskip

Nous suggérons que vous organisiez votre rapport en utilisant des chapitres mais, en fonction de votre projet, rien ne vous empêche d'adopter une structure différente.

\bigskip

Rien n'interdit d'inclure une figure tant qu'elle comprend une légende (ce qui est le cas pour la Figure$~$\ref{myfigure}) et qu'elle est référencée quelque part dans le document (ce qui est le cas dans les parenthèses qui précédent). 


![Une légende sous la figure.](logo-upvm_4.jpg){#myfigure width="4cm" height="2cm"}


Notez que contrairement à une figure, la légende d'un tableau doit être mise **au-dessus** de celui-ci (e.g., voir la Table$~$\ref{tab7.1} en Annexe).



# Revue de la littérature

##  Contenu de l’état de l’art

Il faut toujours faire une étude de la litérature afin de décrire comment ces questions (ou d'autres similaires) ont été traitées par le passé, et également indiquer quelles autres approches pourraient potentiellement être utilisées. Expliquez en quoi vos questions de recherche, ou l'approche que vous pensez utiliser pour les étudiez, sont originales et donc qu'il y a une lacune dans la litérature que vous prévoyez de combler.

\bigskip

Il est aussi bon de noter que citer un article paru (récemment) dans un journal de qualité (telle que mesurée par https://www.scimagojr.com/) est un bon moyen de justifier de la véracité ou de la pertinence de certaines de vos déclarations. Cela peut aider à rendre un propos vague (e.g., «Cette méthode statistique est en général efficace dans notre contexe.») plus crédible.

## Détails techniques

Afin d'inclure vos propres références dans ce rapport, nous vous encourageant fortement à utiliser BibTeX (par exemple en conjonction avec le logiciel JabRef). Sauvegardez vos références dans un fichier nommé `references.bib`.

\bigskip

Afin de citer des références dans un texte, utiliser la syntaxe décrite dans ce document: https://doc.isara.fr/tuto-zothero-5-bibtex-rmarkdown-zotero/.

À titre d'exemple, nous citons ici l'excellent ouvrage sur R Markdown de @Xie2018.

# Matériel et Méthodes

## Logiciels

R et Python sont les logiciels à privilégier pour la Science des Données. Parfois, vous voudrez aussi utiliser des outils `bash` tels que `awk` ou `sed` qui s'exécutent très rapidement. Bien sûr, pour assurer une reproductibilité maximale, vous devriez utiliser un outil de gestion des versions («versioning») tel que `Git` et R Markdown (ou un Notebook Jupyter), par exemple via Google Colab ou RStudio dans les nuages. Évitez d'utiliser Word!

\bigskip

 Il est de votre responsabilité de citer les versions des logiciels que vous utilisez, ainsi que de donner des informations sur l'ordinateur qui vous a servi pour les analyses (système d'exploitation, vitesse du processeur, etc.). Il est bon également de justifier votre choix des logiciels utilisés (e.g., expérience antérieure, présence d'une fonctionnalité particulière, etc.). En effet, un bon scientifique des données agit de façon réfléchie.
 
\bigskip

Il ne faut pas faire une liste plate mais plutot une liste organisée: les outils de communication, les outils de gestion de projet, les outils de programmation, etc.


## Description des Données

Comment les données sont-elles stockées? Quelles sont les tailles des fichiers en jeu? Combien y a t-il de fichiers? Combien d'unités statistiques? Combien de variables? etc.

## Nettoyage des données

Comment gérez-vous les données manquantes, etc. ?

## Étapes de Pré-traitements

Quelles transformations avez-vous effectuées sur vos données pour les rendre utilisables?

## Modélisation de la base de données

Proposer un modèle conceptuel des données (UML ou entité relation) sous ma forme d’un schéma (e.g., Figure$~$\ref{uml}).

![Relations.](uml.png){#uml width="8cm" height="4cm"}

## Modélisation statistique

Quelles méthodes de statistiques ou d'apprentissage machine allez-vous utiliser? Donner les équations mathématiques de ces méthodes et lister tous les présupposés («assumptions») que vous devez faire sur les données afin d'utiliser ces méthodes (e.g., normalité, homoscédasticité, existence de moments, indépendance, etc.).

Il est également bon d'indiquer quelles sont les avantages et les limites de ces méthodes.

## Méthodologie de l'évaluation

Indiquer comment vous allez évaluer le temps de calcul. Donner des mesures liées à la prédiction (comme le rappel, la précision, la courbe roc, etc.) et expliquez ce que ces mesures signifient.

## Evaluation pour les interfaces centrées sur les utilisateurs

Vous devrez mettre en place un protocole éventuellement sous forme d'un questionnaire (à mettre en annexe de ce manuscrit) ou d'un entretien. Ce protocole sera proposé à des utilisateurs après une mise en situation. L'objectif de ce retour d'expérience est d'évaluer 3 critères : l'Utilisabilité, l'Utilité et l'Acceptabilité. Ci-dessous des exemples de critères.

1. Utilisabilité

 A1. Facilité pour comprendre l'outil
 
 A2. Confort d’utilisation (simple, maniable)
 
 A3. Charge de travail (durée de la préparation, charge cognitive, ressources attentionnelles)
 
 A4. Flexibilité : outil modifiable et/ou adaptable 

2. Utilité

 B1. Pertinence des objectifs poursuivis par les utilisateurs de l'application
 
 B2. Pertinence de la nature et de l'ordre des tâches 
 
 B3. Apports de l’outil par comparaison avec les autres outils ou techniques disponibles
 
 B4. Constats d'intérêt, d'attention et de motivation

3. Acceptabilité

 C1. Compatibilité avec l'éthique
 
 C2. Compatibilité avec les fonctions de l'utilisateurs
 
# Analyse Exploratoire des Données

Tout étude impliquant des données doit obligatoirement inclure une analyse exploratoire préalable. Celle-ci permet de mieux comprendre l'information contenue dans les données.

Il faut produire de nombreux résumés graphiques (e.g., histogrammes, nuages de points, boxplots, etc.) et numériques (e.g., médiane, moyenne, variance, etc.) et conserver les plus pertinents (les autres pouvant être gardés en Annexe).

## Utiliser R {.fragile}

Il est facile d'inclure des codes R dans votre rapport, qui seront exécutés à la volée (i.e., lors de la traduction de votre fichier `Rmd` en fichier `PDF` ou `DOC`). Par exemple:


```r
boxplot(cars, col = c("#5975a4", "#cc8963"))
```

![\label{fig:boxplots}Two boxplots.](ter-UPV-report-template_files/figure-latex/unnamed-chunk-1-1.pdf) 

```r
colMeans(cars)
```

```
## speed  dist 
## 15.40 42.98
```

## Utiliser Python {.fragile}

Il est aussi facile d'inclure des codes Python dans votre rapport si vous avez préalablement installé le package R `reticulate` (https://cran.r-project.org/web/packages/reticulate/vignettes/r_markdown.html). Voici quelques exemples:


```python
print("Python peut être utilisé avec R Markdown!")
```

```
## Python peut être utilisé avec R Markdown!
```

```python
import sys
print(sys.version)
```

```
## 2.7.16 (default, Oct 10 2019, 22:02:15) 
## [GCC 8.3.0]
```



```python
import numpy as np
np.random.seed(1)
np.random.normal(0.0, 1.0, size=10)
```

```
## array([ 1.62434536, -0.61175641, -0.52817175, -1.07296862,  0.86540763,
##        -2.3015387 ,  1.74481176, -0.7612069 ,  0.3190391 , -0.24937038])
```


```python
import pandas as pd
import matplotlib.pyplot as plt
df=pd.DataFrame([[1, 2], [3, 4], [4, 3], [2, 3]])
fig = plt.figure(figsize=(4, 4))
for i in df.columns:
    ax=plt.subplot(2,1,i+1) 
    df[[i]].plot(ax=ax)
    print(i)

plt.show()
```

![\label{fig:boxplots}Two curves.](ter-UPV-report-template_files/figure-latex/unnamed-chunk-4-1.pdf) 




# Analyse et Résultats

## Un premier modèle

Avoir un modèle très simple est toujours une bonne chose. Cela vous permet de calibrer tout résultat obtenu par la suite avec un modèle plus élaboré. Par ailleurs, il est mieux d'utiliser un modèle simple que l'on maîtrise bien.

\bigskip

Par exemple, on peut utiliser un modèle de régression linéaire

$$
Y_i = \beta_0 + \beta_1 x_{1i} + \cdots +\beta_p x_{pi} + \epsilon_i, \qquad i=1,\ldots,n.
$$
où l'on présuppose que les $\epsilon_i$ sont i.i.d.\ $N(0,1)$.


## Quelques exemples de résultats attendus

- Un tableau comparant les résultats d'une classification:

  ![](perf.png){width=12cm height=5cm}

  (Il serait sans doute mieux de remplacer 71 par 71.0 et 64 par 64.0 dans ce tableau.)

- Il serait sans doute mieux de permuter les éléments de la légende ci-dessous.
  
  ![Un exemple de graphe d'évolution temporelle](nn.png){#figtemp width=13cm height=5cm}



- Un exemple de tableau d’utilisabilité:

  ![](grille-devaluation-de-lutilisabilite.png){width=14cm height=14cm}


# Discussion

Placer les résultats que vous avez obtenus dans le chapitre précédent en perspective par rapport au problème étudié.

# Conclusion et perspectives {.label:ccl}

Quelles sont les conclusions principales? Quelles sont vos recommandations pour le commanditaire? Quelles analyses subséquentes pourraient être faites dans le futur?

\bigskip

On attend de vous deux types de perspectives : des perspectives à court terme pour améliorer rapidement votre approche et des perspectives à plus long termes qu’elles soient liées à la science des données ou au domaine métier pour lequel vous avez travaillé.


# Bibliographie {-}

<div id="refs"></div>

\bibliographystyle{elsarticle-harv}
\bibliography{references}

# Annexes {-}

## **Codes** {-}

Ajouter vos codes informatique ici s'ils ne sont pas trop volumineux. Dans le cas contraire, déposez-le sur un dépôt GitHub dont vous fournirez le lien.

## **Tables** {-}

Si vous avez des tableaux supplémentaires, vous pouvez les ajouter ici.

Utiliser https://www.tablesgenerator.com/markdown_tables pour créer des tables Markdown simples, ou bien utiliser \LaTeX.

| Les tables   |        sont       |  cool |
|--------------|:-----------------:|------:|
| col 1 est    |  alignée à gauche | $1600 |
| col 2 est    |     centrée       |   $12 |
| col 3 est    | alignée à droite  |    $1 |

Table: une légende au-dessus du tableau. \label{tab7.1}

Aligner les nombres de la troisième colonne sur la droite permet d'afficher les unités au-dessus des unités, les dizaines au-dessus des dizaines, etc. Il faut toujours privilégier cette présentation.

