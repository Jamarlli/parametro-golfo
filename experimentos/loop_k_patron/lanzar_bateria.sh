#!/usr/bin/env bash
# Lanza la batería de looping uno detrás de otro. Desde la raíz del repositorio:
#   bash experimentos/loop_k_patron/lanzar_bateria.sh --smoke             # 10 pasos y 1 checkpoint por run
#   bash experimentos/loop_k_patron/lanzar_bateria.sh                     # los 6 runs de verdad
#   bash experimentos/loop_k_patron/lanzar_bateria.sh k3_ciclo k3_capa    # solo esos
# Opciones: --smoke, --no-compile, --dtype bf16|fp16, --microbatch N. NGPU=4 usa torchrun con 4 GPUs.
# Si un run se corta, volver a lanzarlo sigue desde su último checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."

smoke=0
extra=()
runs=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) smoke=1 ;;
    --no-compile) extra+=(--no-compile) ;;
    --dtype|--microbatch) extra+=("$1" "$2"); shift ;;
    k[1-4]_ciclo|k[1-4]_capa) runs+=("$1") ;;
    *) echo "argumento no válido: $1" >&2; exit 2 ;;
  esac
  shift
done
[ ${#runs[@]} -gt 0 ] || runs=(k2_ciclo k2_capa k3_ciclo k3_capa k4_ciclo k4_capa)

ngpu=${NGPU:-1}
if [ "$ngpu" -gt 1 ]; then launcher=(torchrun --nproc_per_node="$ngpu"); else launcher=(python); fi

for run in "${runs[@]}"; do
  k=${run:1:1}
  patron=${run#*_}
  if [ $smoke -eq 1 ]; then
    out=resultados/loop_k_patron/smoke/$run
    rm -rf "$out"
    args=(--pasos 10 --solo-checkpoint-final)
  else
    out=resultados/loop_k_patron/$run
    args=()
  fi
  echo "=== $run -> $out"
  "${launcher[@]}" experimentos/loop_k_patron/train.py --loops "$k" --patron "$patron" \
    --salida "$out" "${args[@]}" "${extra[@]}"
done
echo "=== hecho: ${runs[*]}"
