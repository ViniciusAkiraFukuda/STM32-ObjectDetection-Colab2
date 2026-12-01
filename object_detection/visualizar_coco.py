
from pathlib import Path
import json
import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# ===============================================
# CONFIGURAÇÕES
# ===============================================

BASE = Path(
    r"C:\STM32AI\stm32ai-modelzoo-services"
    r"\object_detection\datasets\cats_dogs_detectionv3"
)

CONJUNTO = "train"
QUANTIDADE = 6

# ===============================================
# CARREGAR ANOTAÇÕES COCO
# ===============================================

pasta = BASE / CONJUNTO

arquivo_json = pasta / "_annotations.coco.json"

with arquivo_json.open("r", encoding="utf-8") as f:
    coco = json.load(f)

categorias = {
    c["id"]: c["name"]
    for c in coco["categories"]
}

anotacoes_por_imagem = {}

for anotacao in coco["annotations"]:
    imagem_id = anotacao["image_id"]

    anotacoes_por_imagem.setdefault(
        imagem_id, []
    ).append(anotacao)

imagens = random.sample(
    coco["images"],
    min(QUANTIDADE, len(coco["images"]))
)

# ===============================================
# DESENHAR BOUNDING BOXES
# ===============================================

for info in imagens:
    caminho = pasta / info["file_name"]

    if not caminho.is_file():
        print("Imagem não encontrada:", caminho)
        continue

    imagem = Image.open(caminho).convert("RGB")

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.imshow(imagem)

    for anotacao in anotacoes_por_imagem.get(
        info["id"], []
    ):
        x, y, largura, altura = anotacao["bbox"]

        classe = categorias[anotacao["category_id"]]

        cor = "green" if classe == "cat" else "blue"

        retangulo = patches.Rectangle(
            (x, y),
            largura,
            altura,
            linewidth=2,
            edgecolor=cor,
            facecolor="none"
        )

        ax.add_patch(retangulo)

        ax.text(
            x,
            max(0, y - 5),
            classe,
            color="white",
            fontsize=11,
            bbox={
                "facecolor": cor,
                "alpha": 0.8,
                "pad": 2
            }
        )

    ax.set_title(info["file_name"])
    ax.axis("off")

    plt.tight_layout()
    plt.show()
