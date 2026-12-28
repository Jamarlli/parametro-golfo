# Looping puro: número de vueltas y patrón

El baseline con bloques reutilizados. Siempre se ejecutan 12 capas, pero solo hay 12/k bloques distintos. Datos, orden, hiperparámetros y checkpoints son los del [baseline](../../baseline/README.md), así que el cómputo es el mismo en todos los runs.

| k | Bloques únicos | Parámetros únicos | `ciclo` | `capa` |
|:-:|:-:|---:|---|---|
| 1 | 12 | 97.638.912 | baseline (1,1688) | baseline |
| 2 | 6 | 55.111.680 | 0-5, 0-5 | 0,0, 1,1, …, 5,5 |
| 3 | 4 | 40.935.936 | 0-3, 0-3, 0-3 | 0,0,0, 1,1,1, …, 3,3,3 |
| 4 | 3 | 33.848.064 | 0-2 × 4 | 0,0,0,0, 1,1,1,1, 2,2,2,2 |

Los parámetros ejecutados por forward son 97.638.912 en todos. Los checkpoints se guardan como un GPT-NeoX normal de 12 capas, con los bloques copiados en el orden de ejecución, y se evalúan igual que el baseline.

Todos los comandos van desde la raíz del repositorio, con el entorno de la [guía para agentes](../../AGENTS.md#preparar-el-entorno) más `pyarrow` y `pytest`.

## Probar

```bash
python -m pytest experimentos/loop_k_patron/test_loop_k_patron.py -v   # CPU, sin datos
```

La prueba corta hace 10 pasos y guarda un checkpoint por run en `resultados/loop_k_patron/smoke/`. La primera vez descarga el primer fichero del dataset (unos 830 MB).

## Torre (Windows, RTX 5090)

```powershell
.\experimentos\loop_k_patron\lanzar_bateria.ps1 -Smoke
.\experimentos\loop_k_patron\lanzar_bateria.ps1
.\experimentos\loop_k_patron\lanzar_bateria.ps1 -Runs k3_ciclo,k3_capa   # solo algunos
python experimentos\loop_k_patron\evaluar_y_resumir.py
```

Va sin `torch.compile`, que suele fallar en Windows. `-Compile` lo activa y `-Microbatch 32` aprovecha los 32 GB.

## Colab

```bash
!git clone -b exp/loop-k-y-patron https://github.com/SpaniSLM/parametro-golfo
%cd parametro-golfo
!pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' pyarrow
!bash experimentos/loop_k_patron/lanzar_bateria.sh --smoke --dtype fp16 --microbatch 8
!bash experimentos/loop_k_patron/lanzar_bateria.sh k2_ciclo --dtype fp16 --microbatch 8
!python experimentos/loop_k_patron/evaluar_y_resumir.py k2_ciclo
```

En una T4 usa `--dtype fp16`, porque no tiene BF16. En una A100 o L4 quita esa opción. Colab corta las sesiones: guarda `resultados/` en Drive y vuelve a lanzar el mismo run para seguir desde el último checkpoint.

## Kaggle

Igual que Colab. Con dos T4 usa las dos con `NGPU=2 bash experimentos/loop_k_patron/lanzar_bateria.sh --dtype fp16 --microbatch 8`.

## Salidas

En `resultados/loop_k_patron/<run>/` quedan `ck_010` a `ck_100`, `log.jsonl`, `resumen.json` (parámetros únicos y ejecutados, FLOPs, horas de GPU, VRAM) y `lm_eval/`. La comparación con el baseline va a `resultados/loop_k_patron/tabla_resultados.md`.
