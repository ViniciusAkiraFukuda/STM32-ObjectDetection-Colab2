# STM32 Object Detection Colab (primeira extração)

Somente treinamento PyTorch. Mantém a arquitetura/modelos/dataloaders/trainer da ST e os utilitários compartilhados. Não é uma versão livre de TensorFlow: o parser e módulos common ainda dependem dele. Não inclui outras aplicações de alto nível. O arquivo original de entrada é mantido para referência, não para execução. Quantização/deploy devem ser feitos na instalação original.

## Gerar no Windows
Extraia o kit em C:\STM32AI\od_builder (ou outro lugar). No CMD:

```
cd /d C:\STM32AI\od_builder
python criar_repositorio_od.py --source "C:\STM32AI\stm32ai-modelzoo-services" --dest "C:\STM32AI\STM32-ObjectDetection-Colab" --config "C:\caminho\user_config_training.yaml"
```

Ajuste os caminhos. `--source` precisa conter `api/api.py`, `common/` e `object_detection/stm32ai_main.py`. `--dest` não pode existir. Nenhum arquivo original será alterado. Se o código ST tiver outra estrutura, a extração interrompe com mensagem. O YAML é copiado sem alteração. Pesos locais e datasets devem ser transferidos separadamente para o Drive; o script ignora alguns formatos grandes, mas revise os arquivos antes de publicar. Não publique dados, pesos ou código sem verificar as permissões/licenças.

Abra um repositório privado vazio no GitHub, e na pasta de saída execute `git init`, `git add .`, `git commit -m "Object detection training"`, `git branch -M main`, `git remote add origin <URL_DO_REPO>` e `git push -u origin main`. Para evitar GitHub, compacte apenas o novo repositório e extraia no Colab. Nunca inclua credenciais no notebook.

## Colab
Use `train_colab.ipynb`, ajuste o local do repo, dataset e caminhos do YAML. Para reduzir I/O, copie dataset do Drive para /content. Não baixe outro dataset. Salve resultados no Drive (Hydra e MLflow). O YAML original não é reescrito; passe overrides pelo CLI. Use a GPU do Colab. Se o pip indicar conflito com constraints, não remova constraints às cegas; examine as versões. Não execute o requirements oficial completo.

## Limites
A lista de requirements é uma primeira aproximação baseada nas dependências oficiais; outros módulos transitivos ou wheels podem ser necessários conforme a versão ST e o modelo. Não há garantia de treino completo antes do smoke test. A API foi reduzida para registrar somente wrappers PyTorch OD (sem prediction). O código common e a árvore TF de OD foram mantidos deliberadamente para compatibilidade com o parser. ClearML não é inicializado pelo novo main, mas sua biblioteca é mantida se o trainer precisar. `relatorio_imports.json` lista imports estáticos de outras aplicações, inclusive em arquivos que não são executados. Se um erro aparecer no teste de import, envie o traceback integral. Este kit não contém o código proprietário ST: ele extrai da sua instalação existente. Nenhum GitHub remoto foi criado automaticamente.
"# STM32-ObjectDetection-Colab2" 
