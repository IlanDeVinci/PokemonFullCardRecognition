# Package d'index CLIP + FAISS

Ce dossier contient l'index FAISS et les IDs des images de référence utilisés pour la reconnaissance de cartes.

Fichiers typiques
- `index.faiss` : index FAISS sérialisé contenant (généralement) les vecteurs de référence.
- `ids.npy` : tableau numpy (dtype object) listant les chemins/IDs correspondant à chaque vecteur dans l'index.
- `meta.json` (optionnel) : métadonnées additionnelles (nom, edition, langue...).
- `embeddings.npy` (optionnel) : dump des embeddings des références (utile pour reconstruire un index si incompatibilité FAISS).
- `clip_torchscript.pt` (optionnel) : modèle CLIP exporté en TorchScript pour inference offline.

Objectif
--------
Permettre à une autre machine d'effectuer une recherche par similarité (reconnaissance) en fournissant seulement :
- le vecteur d'une requête (généré localement à partir d'une image),
- `index.faiss` et `ids.npy` (pour retrouver l'ID de la référence la plus proche).

Prérequis (sur la machine cible)
---------------------------------
- Python 3.8+
- pip
- Si tu peux recréer le modèle CLIP (internet disponible) : `open-clip-torch`, `torch`, `faiss-cpu` (ou `faiss-gpu` via conda), `Pillow`, `numpy`.
- Si offline et tu fournis `clip_torchscript.pt` : `torch`, `faiss-cpu`, `Pillow`, `numpy` suffisent.

Installations recommandées (PowerShell)
-------------------------------------
Si tu peux installer `open-clip` :
```powershell
pip install open-clip-torch faiss-cpu pillow numpy torch tqdm
```
Si tu veux GPU/FAISS-GPU, installe `faiss-gpu` via conda plutôt que pip.

Exemples d'utilisation
----------------------

1) Recherche avec `open-clip` (recréer modèle localement)

```python
import numpy as np
import faiss
import open_clip
import torch
from PIL import Image

INDEX = 'path\\to\\index.faiss'
IDS = 'path\\to\\ids.npy'
QUERY = 'path\\to\\query.jpg'

index = faiss.read_index(INDEX)
ids = np.load(IDS, allow_pickle=True)

# load model & preprocess
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model.to('cpu').eval()

img = Image.open(QUERY).convert('RGB')
inp = preprocess(img).unsqueeze(0).to('cpu')
with torch.no_grad():
    emb = model.encode_image(inp).cpu().numpy().astype('float32')
emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

D, I = index.search(emb, 5)
for score, idx in zip(D[0], I[0]):
    print(score, ids[idx])
```

2) Recherche avec un modèle TorchScript (offline)

```python
import numpy as np, faiss, torch
from PIL import Image

index = faiss.read_index('path\\to\\index.faiss')
ids = np.load('path\\to\\ids.npy', allow_pickle=True)
ts = torch.jit.load('path\\to\\clip_torchscript.pt').eval()

# Attention : il faut reproduire le même préprocessing que celui utilisé lors de l'export TorchScript
img = preprocess(Image.open('query.jpg').convert('RGB')).unsqueeze(0)
with torch.no_grad():
    emb = ts(img).cpu().numpy().astype('float32')
emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
D,I = index.search(emb, 5)
```

Vérifier le contenu de l'index
-----------------------------
Pour confirmer que l'index contient bien `N` vecteurs et éventuellement extraire les embeddings :

```python
import faiss
idx = faiss.read_index('path\\to\\index.faiss')
print('ntotal =', idx.ntotal)
print('class =', idx.__class__.__name__)
# tenter de récupérer vecteur 0
try:
    v0 = idx.reconstruct(0)
    print('reconstruct OK, dim =', v0.shape)
except Exception as e:
    print('reconstruct non supporté :', e)
# si index possède xb (IndexFlat), on peut dumper
if hasattr(idx, 'xb'):
    import numpy as np
    np.save('embeddings_from_index.npy', np.array(idx.xb))
```

Recréer l'index localement (si incompatibilité FAISS)
---------------------------------------------------
Si tu fournis `embeddings.npy` :

```python
import numpy as np, faiss
embs = np.load('embeddings.npy')   # shape (N,D), float32
d = embs.shape[1]
index = faiss.IndexFlatIP(d)   # inner product on normalized vectors
index.add(embs)
faiss.write_index(index, 'index_rebuilt.faiss')
```

Manifest & métadonnées recommandés
----------------------------------
Ajoute un `manifest.txt` ou `meta.json` contenant au minimum :
- `model_name`: ex. `ViT-B-32`
- `pretrained`: ex. `laion2b_s34b_b79k`
- `embed_dim`: ex. `512`
- `faiss_version`: version utilisée
- `notes`: comment sur normalisation (ex. L2-normalized embeddings for IP search)

Packaging / transfert
---------------------
- Archive le dossier (Windows PowerShell) :
```powershell
Compress-Archive -Path data\\* -DestinationPath package.zip
```
- Sur la machine cible, dézippe puis teste la lecture de l'index:
```powershell
python - <<'PY'
import faiss
idx = faiss.read_index('index.faiss')
print('ntotal =', idx.ntotal)
PY
```

Dépannage rapide
----------------
- Erreur `could not open ... for writing` : crée le dossier parent avant d'écrire (le script d'export le fait déjà).
- Incompatibilité FAISS (index non lisible) : reconstruis l'index depuis `embeddings.npy` si fourni.
- Scores négatifs/étranges : vérifie si l'index a été construit pour inner-product (IP) sur vecteurs normalisés (cosine) ou pour L2.

Besoin d'aide supplémentaire
---------------------------
Si tu veux que je fournisse :
- un script `load_and_search.py` qui détecte automatiquement `clip_torchscript.pt` ou utilise `open-clip`,
- un `manifest.txt` généré automatiquement dans ton dossier `data/`,
- ou que j'extraie pour toi les embeddings depuis `data/index.faiss` (si l'index le permet),

dis‑moi lequel et je l'ajoute.

---
Fichier généré automatiquement — mis à jour par l'outil d'export.
