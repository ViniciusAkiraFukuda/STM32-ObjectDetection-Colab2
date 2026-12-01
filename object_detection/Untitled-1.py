
import re

def reconstruir_placa(detections):
    """
    detections: lista de dicionários:
      {"char": "A", "x": 20, "y": 30,
       "w": 15, "h": 30, "score": 0.95}

    x, y representam o centro da caixa.
    """

    if len(detections) != 7:
        return None

    # Ordena os caracteres de cima para baixo.
    ordenados = sorted(detections, key=lambda d: d["y"])

    # Identifica o layout pela separação vertical.
    alturas = [d["h"] for d in ordenados]
    altura_media = sum(alturas) / len(alturas)

    centros_y = [d["y"] for d in ordenados]
    maior_gap = max(
        range(6),
        key=lambda i: centros_y[i+1] - centros_y[i]
    )

    gap = centros_y[maior_gap+1] - centros_y[maior_gap]

    # Moto: 3 caracteres superiores e 4 inferiores.
    if maior_gap == 2 and gap > altura_media * 0.55:
        linha1 = sorted(ordenados[:3], key=lambda d: d["x"])
        linha2 = sorted(ordenados[3:], key=lambda d: d["x"])
        resultado = linha1 + linha2
        layout = "moto"
    else:
        resultado = sorted(detections, key=lambda d: d["x"])
        layout = "carro"

    texto = "".join(d["char"] for d in resultado)

    padrao = (
        r"[A-Z]{3}[0-9]{4}"
        r"|[A-Z]{3}[0-9][A-Z][0-9]{2}"
    )

    if not re.fullmatch(padrao, texto):
        return None

    return {
        "placa": texto,
        "layout": layout
    }
