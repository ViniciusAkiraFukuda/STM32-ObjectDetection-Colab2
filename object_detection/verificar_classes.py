
from pathlib import Path
from collections import Counter
import json

BASE = Path(
    r"C:\STM32AI\stm32ai-modelzoo-services"
    r"\object_detection\datasets\cats_dogs_detectionv3"
)

for conjunto in ["train", "valid", "test"]:
    arquivo = BASE / conjunto / "_annotations.coco.json"

    with arquivo.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    categorias = {
        c["id"]: c["name"]
        for c in dados["categories"]
    }

    contagem = Counter(
        a["category_id"]
        for a in dados["annotations"]
    )

    print(f"\n===== {conjunto.upper()} =====")

    for id_classe, nome in categorias.items():
        print(
            f"{nome}: "
            f"{contagem.get(id_classe, 0)} caixas"
        )
