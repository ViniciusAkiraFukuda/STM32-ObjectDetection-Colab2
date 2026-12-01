
from pathlib import Path
import json

BASE = Path(
    r"C:\STM32AI\stm32ai-modelzoo-services"
    r"\object_detection\datasets\cats_dogs_detectionv3"
)

for conjunto in ["train", "valid", "test"]:
    pasta = BASE / conjunto
    anotacao = pasta / "_annotations.coco.json"

    print(f"\n===== {conjunto.upper()} =====")

    if not anotacao.is_file():
        print(f"Não encontrado: {anotacao}")
        continue

    with anotacao.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    imagens = coco.get("images", [])
    caixas = coco.get("annotations", [])
    categorias = coco.get("categories", [])

    print("Imagens:", len(imagens))
    print("Bounding boxes:", len(caixas))
    print("Classes:")

    for categoria in categorias:
        print(
            f"  ID {categoria['id']}: "
            f"{categoria['name']}"
        )
