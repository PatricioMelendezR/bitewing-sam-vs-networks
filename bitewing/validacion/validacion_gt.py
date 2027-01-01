"""
Validacion independiente de la numeracion del ground truth.

Dos evaluadores (el especialista supervisor y un segundo radiologo que no participo en la anotacion) asignan, a
ciegas e independientemente, el codigo FDI a cada contorno del ground truth en una muestra de pacientes de test
(herramienta numerar_ciego.py). Se mide el acuerdo con el ground truth y entre evaluadores, y, tras resolver las
discrepancias por consenso, se recalcula la exactitud de numeracion de las redes con la referencia corregida.

  muestra   selecciona la muestra estratificada (semilla fija) y crea el paquete ciego: imagenes, una mascara por
            pieza con un identificador sin numero, piezas.csv, la herramienta e instrucciones. La clave (id -> FDI)
            queda FUERA del paquete, en validacion_gt/clave.csv.
  analizar  acuerdo y kappa de Cohen (IC 95 % bootstrap de pacientes) de cada evaluador con el ground truth y
            entre evaluadores, por subgrupos; piezas omitidas y contornos marcados; tabla de discrepancias para el
            consenso. Con --consenso (la tabla completada) recalcula la numeracion de las redes.

    python -m bitewing.validacion.validacion_gt muestra
    python -m bitewing.validacion.validacion_gt analizar [--consenso datos\\procesadas\\validacion_gt\\consenso.csv]
"""
from __future__ import annotations

import argparse
import shutil
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bitewing.redes.analizar_numeracion import atributos_gt
from bitewing.comun.metricas import bien_numerada
from bitewing.comun.data_manager import PatientAnnotationStore

DATOS = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas"))
VAL = DATOS / "validacion_gt"
SEMILLA, N_BOOT = 42, 2000
# Estratos de pacientes de test (exclusivos, en este orden) y pacientes por estrato
ESTRATOS = [("temporales", 4), ("espacio", 11), ("resto", 10)]
REDES = {"U-Net": "unet", "DeepLabV3+": "deeplabv3plus", "SegFormer": "segformer"}

INSTRUCCIONES = """# Numeracion FDI a ciegas: instrucciones para el evaluador

Gracias por participar. La tarea es asignar el codigo FDI a cada pieza delimitada en {n_rad} radiografias
bitewing de {n_pac} pacientes ({n_piezas} piezas). Calcule alrededor de 1 minuto por radiografia; puede trabajar
en varias sesiones, porque la herramienta guarda cada respuesta y retoma donde lo dejo.

Trabaje de forma independiente: no consulte las respuestas de otro evaluador ni otras fuentes sobre estos
pacientes. Los contornos no traen numero y su orden (izquierda a derecha) no indica nada.

## Inicio

    python numerar_ciego.py --paquete . --evaluador <sus iniciales>

(requiere Python 3 con numpy y opencv-python; ejecutar desde esta carpeta)

## Pantalla

- A la izquierda, la radiografia; la pieza activa aparece resaltada en amarillo. Las piezas ya numeradas se ven
  en verde con su codigo; las pendientes, en azul.
- A la derecha, las cuatro radiografias de la serie: 1 molar derecha, 2 premolar derecha, 3 premolar izquierda,
  4 molar izquierda. Puede usarlas como contexto, como en la lectura clinica.

## Teclas

| Tecla | Accion |
|---|---|
| 0-9 y Enter | escribir y confirmar el codigo FDI de la pieza activa (pasa a la siguiente) |
| Retroceso | borrar lo escrito |
| D / A | pieza siguiente / anterior |
| Clic izquierdo | seleccionar la pieza bajo el cursor |
| N | pieza no identificable (no puede asignarle un numero) |
| X | marcar o desmarcar un contorno incorrecto (no corresponde a una pieza, abarca dos piezas o corta mucho la pieza); igual asigne el numero si puede |
| Clic derecho | marcar una pieza visible que NO tiene contorno; luego escriba su codigo y Enter |
| U | borrar la ultima pieza sin contorno marcada en la radiografia |
| M / B | radiografia siguiente / anterior |
| H | mostrar u ocultar los contornos |
| Q o Esc | guardar y salir |

Codigos validos: permanentes 11-18, 21-28, 31-38, 41-48; temporales 51-55, 61-65, 71-75, 81-85.

Al terminar, entregue la carpeta `respuestas` (archivos `<iniciales>.json`, `.csv` y `_omitidas.csv`).
"""


def ordenar_mascaras(mascaras: list[tuple[str, np.ndarray]], alto: int) -> list[tuple[str, np.ndarray]]:
    """Orden neutro: arcada superior (centroide en la mitad de arriba) y luego inferior, de izquierda a derecha."""
    def llave(item):
        ys, xs = np.nonzero(item[1])
        return (int(ys.mean() >= alto / 2), float(xs.mean()))
    return sorted(mascaras, key=llave)


def muestra(_args) -> None:
    attrs = atributos_gt("test")
    por_paciente = attrs.groupby("paciente").agg(temporales=("tipo", lambda s: (s == "deciduous").any()),
                                                 espacio=("vecino_espacio", "any"))
    por_paciente["estrato"] = np.where(por_paciente.temporales, "temporales",
                                       np.where(por_paciente.espacio, "espacio", "resto"))
    rng = np.random.default_rng(SEMILLA)
    elegidos = []
    for estrato, n in ESTRATOS:
        candidatos = sorted(por_paciente.index[por_paciente.estrato == estrato])
        elegidos += list(rng.choice(candidatos, size=min(n, len(candidatos)), replace=False))
    elegidos = list(rng.permutation(elegidos))  # orden de presentacion aleatorio

    paquete = VAL / "paquete"
    if paquete.exists():
        raise SystemExit(f"{paquete} ya existe: no se sobrescribe un paquete que pudo haberse entregado.")
    (paquete / "imagenes").mkdir(parents=True)
    filas_clave, filas_piezas = [], []
    for pid in elegidos:
        st = PatientAnnotationStore(DATOS / "segmentacion_sam_vith", pid)
        for k in range(1, 5):
            r = f"{pid}_{k}"
            img = cv2.imread(str(DATOS / "individuales" / f"{r}.jpg"), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(paquete / "imagenes" / f"{r}.png"), img)
            mascaras = ordenar_mascaras([(t["fdi"], st.load_mask(t)) for t in st.teeth_for_image(f"{r}.jpg")],
                                        img.shape[0])
            (paquete / "mascaras" / r).mkdir(parents=True)
            for j, (fdi, m) in enumerate(mascaras, 1):
                ident = f"p{j:02d}"
                cv2.imwrite(str(paquete / "mascaras" / r / f"{ident}.png"), m.astype(np.uint8) * 255)
                filas_piezas.append({"paciente": pid, "radiografia": r, "id": ident})
                filas_clave.append({"paciente": pid, "radiografia": r, "id": ident, "fdi": fdi,
                                    "estrato": por_paciente.estrato[pid]})
    piezas = pd.DataFrame(filas_piezas)
    piezas.to_csv(paquete / "piezas.csv", index=False)
    clave = pd.DataFrame(filas_clave)
    a = attrs.assign(radiografia=attrs.radiografia.str.removesuffix(".jpg"))
    clave = clave.merge(a[["paciente", "radiografia", "fdi", "tipo", "arcada", "borde", "vecino_espacio",
                           "restaurada"]], on=["paciente", "radiografia", "fdi"], how="left", validate="one_to_one")
    clave.to_csv(VAL / "clave.csv", index=False)
    shutil.copy(Path(__file__).with_name("numerar_ciego.py"), paquete / "numerar_ciego.py")
    (paquete / "INSTRUCCIONES.md").write_text(INSTRUCCIONES.format(
        n_rad=piezas.radiografia.nunique(), n_pac=len(elegidos), n_piezas=len(piezas)), encoding="utf-8")
    resumen = clave.groupby("estrato").agg(pacientes=("paciente", "nunique"), piezas=("id", "size"))
    print(resumen.to_string())
    print(f"{len(elegidos)} pacientes, {piezas.radiografia.nunique()} radiografias, {len(piezas)} piezas")
    print(f"Tipos: {clave.tipo.value_counts().to_dict()}; junto a un espacio: {int(clave.vecino_espacio.sum())}; "
          f"en el borde: {int(clave.borde.sum())}")
    print(f"Paquete ciego: {paquete}\nClave (no entregar): {VAL / 'clave.csv'}")


# ---------------------------------------------------------------- analisis
def kappa(a: pd.Series, b: pd.Series) -> float:
    a, b = a.astype(str), b.astype(str)
    po = (a.values == b.values).mean()
    cats = sorted(set(a) | set(b))
    pa = a.value_counts(normalize=True).reindex(cats, fill_value=0)
    pb = b.value_counts(normalize=True).reindex(cats, fill_value=0)
    pe = float((pa * pb).sum())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def con_ic(df: pd.DataFrame, a: str, b: str) -> dict:
    """Acuerdo (%) y kappa entre las columnas a y b, con IC 95 % bootstrap de pacientes."""
    acuerdo = 100 * (df[a] == df[b]).mean()
    k = kappa(df[a], df[b])
    grupos = {p: g for p, g in df.groupby("paciente")}
    pac = list(grupos)
    rng = np.random.default_rng(SEMILLA)
    boot_a, boot_k = [], []
    for _ in range(N_BOOT):
        g = pd.concat([grupos[p] for p in rng.choice(pac, size=len(pac))])
        boot_a.append(100 * (g[a] == g[b]).mean())
        boot_k.append(kappa(g[a], g[b]))
    return {"n": len(df), "pacientes": len(pac), "acuerdo_pct": acuerdo,
            "acuerdo_ic_inf": np.quantile(boot_a, .025), "acuerdo_ic_sup": np.quantile(boot_a, .975),
            "kappa": k, "kappa_ic_inf": np.nanquantile(boot_k, .025), "kappa_ic_sup": np.nanquantile(boot_k, .975)}


def subgrupos_de(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    s = [("Todas", df)] + [(f"Tipo: {t}", df[df.tipo == t]) for t in
                           ["molar", "premolar", "canine", "third molar", "deciduous"]]
    s += [("Junto a un espacio", df[df.vecino_espacio]), ("En el borde", df[df.borde])]
    return [(n, g) for n, g in s if len(g)]


def emparejar_omitidas(omitidas: pd.DataFrame, a: str, b: str, radio: float = 60.0) -> pd.DataFrame:
    """Empareja las piezas omitidas marcadas por dos evaluadores en la misma radiografia (punto mas cercano a menos
    de `radio` px, cada marca usada una vez). Devuelve una fila por marca con la columna `ambos`."""
    ea = omitidas[omitidas.evaluador == a].reset_index(drop=True)
    eb = omitidas[omitidas.evaluador == b].reset_index(drop=True)
    usadas, filas = set(), []
    for _, r in ea.iterrows():
        c = eb[(eb.radiografia == r.radiografia) & ~eb.index.isin(usadas)]
        j = None
        if len(c):
            dist = np.hypot(c.x - r.x, c.y - r.y)
            if dist.min() < radio:
                j = dist.idxmin()
                usadas.add(j)
        filas.append({"radiografia": r.radiografia, "paciente": r.paciente, "x": r.x, "y": r.y,
                      f"fdi_{a}": r.fdi_evaluador, f"fdi_{b}": eb.loc[j, "fdi_evaluador"] if j is not None else "",
                      "ambos": j is not None})
    for j, r in eb[~eb.index.isin(usadas)].iterrows():
        filas.append({"radiografia": r.radiografia, "paciente": r.paciente, "x": r.x, "y": r.y,
                      f"fdi_{a}": "", f"fdi_{b}": r.fdi_evaluador, "ambos": False})
    return pd.DataFrame(filas)


def analizar(args) -> None:
    cons = pd.read_csv(args.consenso, dtype={"paciente": str, "fdi_gt": str, "consenso": str}) if args.consenso else None
    clave = pd.read_csv(VAL / "clave.csv", dtype={"paciente": str, "fdi": str})
    # Las respuestas entregadas se guardan en validacion_gt/respuestas, fuera del paquete, para que un evaluador no
    # vea las de otro; tambien se leen las que sigan dentro del paquete.
    archivos = {}
    for carpeta in (VAL / "paquete" / "respuestas", VAL / "respuestas"):
        for f in carpeta.glob("*.csv"):
            if not f.stem.endswith("_omitidas"):
                archivos[f.stem] = f.parent
    evaluadores = sorted(archivos)
    if not evaluadores:
        raise SystemExit(f"No hay respuestas en {VAL / 'respuestas'} ni en el paquete")
    df = clave.copy()
    for ev in evaluadores:
        r = pd.read_csv(archivos[ev] / f"{ev}.csv", dtype={"paciente": str, "fdi_evaluador": str})
        r["respuesta"] = np.where(r.no_identificable == 1, "NI", r.fdi_evaluador.fillna(""))
        df = df.merge(r[["radiografia", "id", "respuesta", "contorno_incorrecto"]]
                      .rename(columns={"respuesta": ev, "contorno_incorrecto": f"x_{ev}"}),
                      on=["radiografia", "id"], how="left")
        df[ev] = df[ev].fillna("")
    filas = []
    subgrupos = subgrupos_de(df)
    for ev in evaluadores:
        for nombre, g in subgrupos:
            if len(g):
                filas.append({"comparacion": f"{ev} vs GT", "subgrupo": nombre, **con_ic(g, ev, "fdi"),
                              "sin_responder": int((g[ev] == "").sum()), "no_identificables": int((g[ev] == "NI").sum()),
                              "contornos_marcados": int(g[f"x_{ev}"].fillna(0).sum())})
    for i, a in enumerate(evaluadores):
        for b in evaluadores[i + 1:]:
            for nombre, g in subgrupos:
                if len(g):
                    filas.append({"comparacion": f"{a} vs {b}", "subgrupo": nombre, **con_ic(g, a, b)})
    acuerdo = pd.DataFrame(filas)

    omitidas = []
    for ev in evaluadores:
        o = archivos[ev] / f"{ev}_omitidas.csv"
        if o.exists():
            omitidas.append(pd.read_csv(o, dtype={"paciente": str, "fdi_evaluador": str}))
    omitidas = pd.concat(omitidas) if omitidas else pd.DataFrame()

    discrepantes = df[(df[evaluadores].ne(df.fdi, axis=0)).any(axis=1)]
    disc = discrepantes[["paciente", "radiografia", "id", "fdi"] + evaluadores].rename(columns={"fdi": "fdi_gt"})
    disc = disc.assign(consenso="", comentario="")

    salida = VAL / "analisis"
    salida.mkdir(exist_ok=True)
    acuerdo.to_csv(salida / "acuerdo.csv", index=False)
    ruta_disc = salida / "discrepancias.csv"
    if ruta_disc.exists() and pd.read_csv(ruta_disc, dtype=str)[["consenso", "comentario"]].notna().any(axis=None):
        ruta_disc = salida / "discrepancias_nuevas.csv"  # la tabla completada a mano no se reescribe
    disc.to_csv(ruta_disc, index=False)
    if len(omitidas):
        omitidas.to_csv(salida / "omitidas.csv", index=False)
    pd.set_option("display.width", 250)
    print(acuerdo.round(3).to_string(index=False))
    print(f"\n{len(disc)} piezas con alguna discrepancia -> {ruta_disc} (completar 'consenso')")
    if len(omitidas):
        print(f"Piezas omitidas marcadas: {omitidas.groupby('evaluador').size().to_dict()} "
              f"en {omitidas.groupby('evaluador').radiografia.nunique().to_dict()} radiografias")
        if len(evaluadores) >= 2:
            a, b = evaluadores[:2]
            pares = emparejar_omitidas(omitidas, a, b)
            pares["borde"] = (pares.x < 70) | (pares.x > 570)
            pares.to_csv(salida / "omitidas_emparejadas.csv", index=False)
            amb = pares[pares.ambos]
            print(f"Omitidas marcadas por {a} y {b} en el mismo lugar: {len(amb)} "
                  f"(mismo FDI {int((amb[f'fdi_{a}'] == amb[f'fdi_{b}']).sum())}; en el borde {int(amb.borde.sum())}; "
                  f"{amb.paciente.nunique()} pacientes); solo {a}: {int((pares[f'fdi_{b}'] == '').sum())}, "
                  f"solo {b}: {int((pares[f'fdi_{a}'] == '').sum())}")

    if cons is not None:
        cons = cons[cons.consenso.notna() & (cons.consenso != "")]
        ref = clave.merge(cons[["radiografia", "id", "consenso"]], on=["radiografia", "id"], how="left")
        ref["fdi_ref"] = ref.consenso.fillna(ref.fdi)
        print(f"\nReferencia de consenso: {int((ref.fdi_ref != ref.fdi).sum())} piezas cambian de numero")
        filas = []
        for nombre, arq in REDES.items():
            r = pd.read_csv(DATOS / "evaluacion_cnn" / f"resultados_{arq}_individual_pos_test.csv",
                            dtype={"paciente": str, "fdi": str, "fdi_mayoritario": str})
            r["radiografia"] = r.radiografia.str.removesuffix(".jpg")
            m = ref.merge(r[["radiografia", "fdi", "fraccion_detectada", "fdi_mayoritario"]],
                          on=["radiografia", "fdi"], how="left", validate="one_to_one")
            m["bien_gt"] = bien_numerada(m)
            m["bien_consenso"] = bien_numerada(m, "fdi_ref")
            filas.append({"red": nombre, "piezas": len(m), "bien_gt_pct": 100 * m.bien_gt.mean(),
                          "bien_consenso_pct": 100 * m.bien_consenso.mean(),
                          "errores_que_eran_del_gt": int((~m.bien_gt & m.bien_consenso).sum()),
                          "aciertos_que_eran_errores": int((m.bien_gt & ~m.bien_consenso).sum())})
        redes = pd.DataFrame(filas)
        redes.to_csv(salida / "redes_con_consenso.csv", index=False)
        print(redes.round(2).to_string(index=False))

        # Acuerdo de cada lectura (ground truth original y evaluadores) con la referencia de consenso
        dc = df.merge(ref[["radiografia", "id", "fdi_ref"]], on=["radiografia", "id"])
        filas = [{"comparacion": f"{c} vs consenso", "subgrupo": nombre, **con_ic(g, c, "fdi_ref")}
                 for c in ["fdi"] + evaluadores for nombre, g in subgrupos_de(dc)]
        ac = pd.DataFrame(filas).replace({"comparacion": {"fdi vs consenso": "GT vs consenso"}})
        ac.to_csv(salida / "acuerdo_consenso.csv", index=False)
        print(ac[ac.subgrupo == "Todas"].round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("muestra").set_defaults(f=muestra)
    a = sub.add_parser("analizar")
    a.add_argument("--consenso", type=Path, default=None, help="discrepancias.csv con la columna 'consenso' completada.")
    a.set_defaults(f=analizar)
    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
