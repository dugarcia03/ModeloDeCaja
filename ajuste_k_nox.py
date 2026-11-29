# -*- coding: utf-8 -*-
"""
AJUSTE DE k1 PARA NOx  (rama 'nox-ajuste-k')
============================================
Barre la constante de reaccion de primer orden k1 de NOx y busca el valor que
MINIMIZA el RMSE de la simulacion frente a los datos observados en la estacion
Centro de Alto Rendimiento (CAR). A diferencia de la rama de literatura (donde
k1 se deriva de la Tabla 6.3), aqui k1 es un parametro EMPIRICO: se elige el que
mejor reproduce los datos experimentales.

Reutiliza toda la maquinaria de 'modelo_caja.py' (lectura de inventarios, capa de
mezcla, estaciones, motor del box model y metricas), de modo que el ajuste es
coherente con el modelo principal.

Salidas (en resultados/):
  - barrido_k_NOX.csv   : k1, n, RMSE, MBE, MAE, r para cada k1 probado.
  - barrido_k_NOX.png   : curva RMSE(k1) con el minimo marcado.
Ademas imprime en consola el k1 optimo y sus metricas.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import modelo_caja as m

CONT = "NOX"

# Rejilla de k1 [1/h] a evaluar. Fina cerca de 0 (donde el modelo es estable) y
# mas gruesa despues. Nota: para k1 -> u/L (~0.04 1/h en horas de viento muy
# debil) el estado estacionario diverge; por eso la rejilla util es k1 pequeno.
GRID_K1 = [round(x, 4) for x in list(np.arange(0.0, 0.101, 0.005))]


def preparar_datos():
    """Lee una sola vez todos los insumos comunes y devuelve lo necesario para
    correr el modelo de NOx repetidas veces variando solo k1."""
    idx = m.ventana_horaria()
    H = m.leer_capa_mezcla(idx)
    car = m.leer_estacion(m.ARCH_EST_CAR)
    gua = m.leer_estacion(m.ARCH_EST_GUA)

    info = m.MAPEO[CONT]
    L = m.L_KM * 1000.0
    W = m.W_KM * 1000.0

    Q_td, _ = m.construir_Q_por_tipo_dia(CONT, aplicar_escenario=False)
    Qserie = m.serie_Q_ventana(Q_td, idx)
    u = m.serie_columna(car, "Vel Viento", idx)

    obs = m.serie_columna(car, info["col_car"], idx)
    fondo = m.serie_columna(gua, info["col_gua"], idx)

    pm = info["peso_mol"]
    # NOx viene en ppb en la estacion -> g/m3
    obs_g = m.ppm_a_gm3(obs * 1e-3, pm)
    fondo_g = m.ppm_a_gm3(fondo * 1e-3, pm)
    to_user = lambda x: m.gm3_a_ppm(x, pm) * 1e3  # g/m3 -> ppb

    b = np.nanmin(fondo_g)
    b_serie = np.full(len(idx), b)
    primeros = obs_g[~np.isnan(obs_g)]
    C0 = primeros[0] if primeros.size else b

    return dict(idx=idx, H=H, Qserie=Qserie, u=u, obs_g=obs_g,
                b_serie=b_serie, C0=C0, L=L, W=W, to_user=to_user)


def evaluar_k1(d, k1):
    """Corre el modelo con un k1 dado y devuelve el dict de metricas."""
    C = m.correr_modelo(d["idx"], d["Qserie"], d["b_serie"], d["u"], d["H"],
                        d["C0"], d["L"], d["W"], k1)
    sim = d["to_user"](C)
    obs = d["to_user"](d["obs_g"])
    return m.metricas(sim, obs)


def main():
    os.makedirs(m.DIR_SALIDA, exist_ok=True)
    d = preparar_datos()

    filas = []
    print("=" * 70)
    print(f" AJUSTE DE k1 PARA {CONT}  (minimizando RMSE vs CAR)")
    print("=" * 70)
    print(f" {'k1[1/h]':>8s} {'n':>4s} {'RMSE':>9s} {'MBE':>9s} {'MAE':>9s} {'r':>7s}")
    for k1 in GRID_K1:
        met = evaluar_k1(d, k1)
        filas.append({"k1": k1, **met})
        rmse = met["RMSE"]
        rmse_txt = f"{rmse:9.3f}" if np.isfinite(rmse) else f"{'inf':>9s}"
        print(f" {k1:8.4f} {met['n']:4d} {rmse_txt} "
              f"{met['MBE']:9.3f} {met['MAE']:9.3f} {met['r']:7.3f}")

    df = pd.DataFrame(filas)
    csv_path = os.path.join(m.DIR_SALIDA, "barrido_k_NOX.csv")
    df.to_csv(csv_path, index=False)

    # k1 optimo = menor RMSE finito
    validos = df[np.isfinite(df["RMSE"])]
    best = validos.loc[validos["RMSE"].idxmin()]
    k1_opt = float(best["k1"])

    print("-" * 70)
    print(f" k1 OPTIMO (min RMSE): {k1_opt:.4f} 1/h")
    print(f"   n={int(best['n'])} | RMSE={best['RMSE']:.3f} | "
          f"MBE={best['MBE']:.3f} | MAE={best['MAE']:.3f} | r={best['r']:.3f}")
    print(f" Barrido guardado en: {os.path.basename(csv_path)}")

    # --- Grafica RMSE(k1) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(validos["k1"], validos["RMSE"], "o-", color="tab:blue", lw=1.6)
    ax.scatter([k1_opt], [best["RMSE"]], color="tab:red", zorder=5,
               label=f"optimo k1={k1_opt:.3f} (RMSE={best['RMSE']:.1f})")
    ax.set_xlabel("k1 [1/h]")
    ax.set_ylabel("RMSE [ppb]")
    ax.set_title(f"Ajuste de k1 para {CONT}: RMSE vs k1 (datos CAR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(m.DIR_SALIDA, "barrido_k_NOX.png")
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)
    print(f" Figura guardada en:  {os.path.basename(fig_path)}")
    print("=" * 70)
    return k1_opt


if __name__ == "__main__":
    main()
