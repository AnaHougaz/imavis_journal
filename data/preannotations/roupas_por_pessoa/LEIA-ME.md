# Roupas por pessoa (fine-grained)

As 10 pessoas usam a mesma roupa nas 36 fotos. Os atributos são definidos uma vez por peça e copiados para todas as caixas.
Tudo aqui é sugestão automática. **Não é ground truth até alguém revisar.**

1. **`atributos.csv`** (22 peças): compare com `fotos_ficha/P01.jpg` ... `P10.jpg`, corrija e escreva `ok` na última coluna.
   Use só nomes de `atributos_validos.csv`. Célula vazia = não dá para determinar; não será cobrada do modelo.
2. **Roboflow** (Object Detection): envie as 36 fotos junto com `_annotations.coco.json`. Classes: `P04_shirt`, `P04_pants`...
   - Ajuste a caixa à parte visível da peça. Apague a caixa se a peça não aparece.
   - Desenhe `P01_tshirt` e `P09_tshirt` (peça sob o jaleco) onde forem visíveis: não têm caixa sugerida.
   - Não use as previsões do modelo avaliado para decidir a caixa.
3. **`revisao.csv`**: o que conferir primeiro (prioridade 1 = 150 PPM ou mais).
4. Exporte em COCO, sem resize nem augmentation.

Refazer os arquivos: `python -m src.data.prepare_garment_annotations` (não altera `atributos.csv`).
