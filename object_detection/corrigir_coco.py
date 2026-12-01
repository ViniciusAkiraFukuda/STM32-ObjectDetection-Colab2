
from pathlib import Path
from collections import Counter
import json
import shutil

# Pasta do projeto
PROJETO = Path(__file__).resolve().parent

# Dataset exportado do Roboflow
BASE = PROJETO / "datasets" / "cats_dogs_detectionv3"

# Classes que queremos manter
CLASSES = {
    1: "cat",
    2: "dog",
}

for conjunto in ["train", "valid", "test"]:

    arquivo = BASE / conjunto / "_annotations.coco.json"

    print(f"\n===== {conjunto.upper()} =====")

    if not arquivo.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {arquivo}"
        )

    with arquivo.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    # Confirmar que os IDs atuais correspondem
    # às classes corretas antes de modificar
    categorias_atuais = {
        c["id"]: c["name"]
        for c in dados["categories"]
    }

    if categorias_atuais.get(1) not in ("Cats", "cat"):
        raise ValueError("Classe 1 não corresponde a gato.")

    if categorias_atuais.get(2) not in ("Dogs", "dog"):
        raise ValueError("Classe 2 não corresponde a cachorro.")

    # Impedir remoção de caixas pertencentes
    # a uma classe inesperada
    ids_utilizados = {
        a["category_id"]
        for a in dados["annotations"]
    }

    ids_inesperados = ids_utilizados - set(CLASSES)

    if ids_inesperados:
        raise ValueError(
            f"Existem caixas em classes inesperadas: "
            f"{ids_inesperados}"
        )

    # Backup antes de alterar
    backup = arquivo.with_suffix(".json.bak")

    if not backup.exists():
        shutil.copy2(arquivo, backup)
        print("Backup criado:", backup.name)

    # Remover categoria extra e padronizar nomes
    dados["categories"] = [
        {
            "id": id_classe,
            "name": nome,
            "supercategory": "animal",
        }
        for id_classe, nome in CLASSES.items()
    ]

    # As anotações mantêm seus IDs originais
    with arquivo.open("w", encoding="utf-8") as f:
        json.dump(
            dados,
            f,
            ensure_ascii=False,
            indent=2
        )

    contagem = Counter(
        a["category_id"]
        for a in dados["annotations"]
    )

    print("Imagens:", len(dados["images"]))
    print("Bounding boxes:", len(dados["annotations"]))

    for id_classe, nome in CLASSES.items():
        print(
            f"ID {id_classe} - {nome}: "
            f"{contagem[id_classe]} caixas"
        )

print("\nDataset COCO corrigido com sucesso!")
