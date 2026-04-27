Les fondamentaux c'est tout ce qui décrit la santé financière d'une entreprise — des chiffres qui viennent des bilans et rapports annuels, pas des prix de marché.

Les fondamentaux viennent de GitHub — un dépôt public :

Fredysessie/brvm-data-public sur GitHub

C'est un repo qui contient des fichiers indicator.csv pour chaque action BRVM avec des données financières publiques.

Le script update_fundamentals.py les télécharge automatiquement via l'API GitHub :

Les indicateurs techniques calculés, ce sont des valeurs que tu construis à partir des prix et volumes (comme O, H, L, C, V) pour mieux comprendre le comportement du marché.

👉 Au lieu d’utiliser les prix bruts, tu crées des signaux mathématiques qui aident à détecter des tendances, forces acheteuses/vendeuses ou retournements.

Le modèle prédit que cette action va se classer au 57e percentile parmi toutes les actions — c'est-à-dire qu'elle va faire légèrement mieux que la moyenne du marché BRVM.

Le modèle a été entraîné à classer les actions entre elles, pas à prédire un prix futur.

SGBC surperforme → elle monte plus que toutes les autres
ONTBF sous-performe → elle baisse plus que toutes les autres
BICC est dans la moyenne

Prédire un prix absolu est très difficile et peu fiable. Prédire qu'une action va faire mieux que les autres est plus robuste — c'est ce que font les gérants quantitatifs professionnels. On ne cherche pas à savoir si le marché monte ou baisse, on cherche à identifier les meilleures actions dans n'importe quel contexte de marché.

Le modèle de régression prédit que SGBC sera 1ère parmi 47 actions. Mais être 1er peut vouloir dire 

C'est beaucoup plus difficile à prédire

Le rendement absolu est extrêmement bruité sur la BRVM :

Beaucoup de jours à 0 % (aucune transaction, prix qui ne bouge pas)
Des sauts brutaux sans raison apparente
47 actions seulement → très peu d'observations par action
Le modèle risque d'apprendre du bruit, pas du signal.

Sur les horizons courts c'est quasi impossible

Sur 3 jours, le rendement dépend autant de l'actualité, des flux d'ordres, de l'humeur du marché... que des fondamentaux. Un modèle ML ne peut pas capturer ça.