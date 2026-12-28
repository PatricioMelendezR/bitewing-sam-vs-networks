"""
Preprocesamiento de series bitewing bilaterales (4 radiografías por examen).

Pipeline por imagen:
    1. Lectura en escala de grises (8 bits).
    2. Redimensionamiento con preservación de aspecto + relleno negro a 640x640.
    3. Segmentación del fondo (relleno + esquinas inactivas del sensor). Todas las
       métricas y transformaciones tonales posteriores se calculan SOLO sobre la ROI.
    4. Normalización tonal robusta por percentiles con rodilla en altas luces:
       [p1, ancla] -> [0, 235] y (ancla, max] -> (235, 255], con
       ancla = min(p99, max - 10), de modo que las restauraciones metálicas
       conserven textura interna en lugar de saturarse.
    5. Filtros dinámicos condicionados por métricas de calidad medidas en la ROI
       (sigma de ruido de Immerkær, contraste RMS y varianza del Laplaciano),
       con supresión de halos y protección de altas luces. La regla de contraste
       se activa de forma gradual, en proporción a cuánto baja el contraste RMS
       del umbral, para no granular la dentina de las imágenes que están al borde.
    6. Ajuste de histograma (histogram matching) enmascarado, atenuado y con tope
       de ganancia contra una imagen de referencia: los cuantiles se calculan solo
       con píxeles de ROI, la LUT se mezcla con la identidad según
       --fuerza-histograma y su pendiente se acota redistribuyendo el exceso, de
       modo que el esmalte oclusal no se posterice.
    7. Reimposición del fondo a negro puro (0) y generación del negativo.

Por serie se componen además los lienzos 1x4 y 2x2, en positivo y negativo.

Uso:
    python -m bitewing.preprocesamiento.preprocesamiento_imagenes \
        --entrada datos/originales \
        --salida datos/procesadas \
        --referencia imagen_referencia_gold_standard.jpg
"""

# %% [Importación de librerías]
import argparse
import csv
import json
import os

import cv2
import numpy as np
from skimage.measure import shannon_entropy

# ==========================================
# 1. PARÁMETROS DEL PIPELINE
# ==========================================
TARGET_SIZE = (640, 640)

# --- Segmentación del fondo -------------------------------------------------
# El relleno y las esquinas inactivas del sensor son las zonas casi negras
# conectadas al borde de la imagen. Se excluyen de toda estadística tonal.
UMBRAL_FONDO = 8            # Nivel de gris bajo el cual un píxel es candidato a fondo
CIERRE_FONDO = 9            # Tamaño del elemento estructurante que cierra la ROI
ROI_MINIMA = 0.20           # Fracción mínima de ROI; bajo esto se usa solo el relleno geométrico

# --- Normalización tonal robusta --------------------------------------------
# Sustituye al z-score + min-max, que era prácticamente la identidad (el mínimo
# siempre era 0 por el relleno y el máximo 255 por las restauraciones metálicas).
PERCENTIL_BAJO = 1.0        # Percentil de ROI que se mapea a 0
PERCENTIL_ALTO = 99.0       # Percentil de ROI que se mapea al techo diagnóstico
TECHO_DIAGNOSTICO = 235     # Los 20 niveles restantes quedan como reserva para altas luces
MARGEN_ALTAS = 10           # El ancla superior nunca se acerca más que esto al máximo de la ROI
# El margen es imprescindible: cuando las restauraciones ocupan más del 1 % de la
# ROI (hasta el 5.7 % en la cohorte) el percentil 99 vale 255, la rodilla no llega
# a activarse y todo el tejido se comprime en [0, 235], oscureciendo la imagen
# completa y amontonando el metal en un único nivel.

# --- Umbrales heurísticos de los filtros dinámicos --------------------------
# Recalibrados sobre la ROI ya normalizada tonalmente, que es lo que ve realmente
# `aplicar_filtros_dinamicos` (n = 316 imágenes, muestra aleatoria de 80 exámenes).
# Los umbrales anteriores se medían sobre la imagen completa y sin normalizar,
# donde el 33 % de relleno negro desplazaba las métricas: el contraste RMS nunca
# bajaba de 51 (umbral 40) y la entropía nunca superaba 6.4 (umbral 7.2), de modo
# que las reglas A y B jamás llegaban a activarse y solo actuaba el unsharp.
# Cada umbral se fija en un cuantil de la cohorte, de forma que cada regla corrija
# la cola de imágenes deficientes en lugar de aplicarse a todas o a ninguna.
UMBRAL_RUIDO_SIGMA = 0.94   # Sigma de ruido de Immerkær (P90) -> filtro bilateral
UMBRAL_CONTRASTE = 62.0     # Contraste RMS en ROI (P25) -> CLAHE + gamma adaptativa
UMBRAL_NITIDEZ = 167.0      # Varianza del Laplaciano en ROI (P25) -> unsharp masking

# Filtro bilateral
BILATERAL_D = 7
BILATERAL_SIGMA_COLOR = 35
BILATERAL_SIGMA_SPACE = 7

# CLAHE + corrección gamma adaptativa
CLAHE_CLIP_LIMIT = 1.5      # Antes 4.0 y luego 2.0. La ecualización local amplifica por igual
                            # la anatomía y el ruido del sensor (la relación estructura/grano de
                            # la dentina apenas varía con el límite), así que el exceso solo
                            # añadía granulado y volvía heterogéneo el gris de la dentina.
CLAHE_TILE_GRID = (8, 8)
RANGO_CONTRASTE = 12.0      # Ancho de la rampa de activación bajo UMBRAL_CONTRASTE
# La regla de contraste pasa de binaria a gradual: peso 0 en el umbral (P25 de la
# cohorte) y peso 1 a 12 puntos por debajo (~P3). Así la ecualización completa
# queda reservada a las radiografías realmente deficientes, las que están al borde
# del umbral apenas se tocan, y desaparece la discontinuidad por la que dos
# imágenes de contraste casi idéntico recibían tratamientos opuestos.
# Atenuación previa a la ecualización, ponderada por el mismo peso
PRE_BILATERAL_D = 5
PRE_BILATERAL_SIGMA_COLOR = 20
PRE_BILATERAL_SIGMA_SPACE = 5
GAMMA_MEDIANA_OBJETIVO = 148.0     # Mediana de ROI a la que apunta la gamma adaptativa (P50 de la cohorte)
GAMMA_MIN, GAMMA_MAX = 0.80, 1.25  # Antes gamma fija 0.6, un salto tonal muy grande

# Unsharp masking con supresión de halos: I' = (1 + k) * I - k * G(I),
# recortado al rango local [erosión, dilatación] de la imagen de entrada.
UNSHARP_SIGMA = 2.0
UNSHARP_PESO_ORIGINAL = 1.35
UNSHARP_PESO_DESENFOQUE = -0.35
HALO_KERNEL = 5             # Vecindad del recorte anti-halo

# Protección de altas luces (restauraciones metálicas)
UMBRAL_ALTAS_LUCES = 225    # Nivel a partir del cual se considera restauración/metal
DILATACION_ALTAS = 5        # Dilatación de la máscara antes de suavizarla
SUAVIZADO_ALTAS = 9         # Desenfoque de la máscara para evitar costuras
PESO_ALTAS_LUCES = 0.75     # Cuánto se recupera del tono original en esas zonas

# --- Series excluidas aunque estén completas ----------------------------------
EXCLUSIONES_MANUALES = {
    '041': 'duplicado de 072 (mismo examen; excluido el 22-10-2026)',
}

# --- Histogram matching -----------------------------------------------------
FUERZA_HISTOGRAMA = 0.5    # 0 = sin ajuste, 1 = ajuste completo (comportamiento anterior)
TOPE_GANANCIA = 2.0         # Ganancia máxima de la LUT, en múltiplos de la ganancia media
# El ajuste por cuantiles estira los niveles donde la imagen acumula muchos
# píxeles. En las radiografías sobreexpuestas ese amontonamiento está en el
# esmalte oclusal, y la LUT llegaba a separar niveles de entrada contiguos en
# hasta 10 niveles de salida: el esmalte se posterizaba en un moteado blanco que
# borraba sus márgenes. El tope acota ese salto y el exceso recortado se
# redistribuye entre los tramos que no lo alcanzan, igual que hace CLAHE con el
# histograma local, de modo que el recorrido total de la LUT no se pierde.

EPSILON = 1e-8

# Núcleo de Immerkær (1996) para estimación rápida de la varianza de ruido
_KERNEL_RUIDO = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


# ==========================================
# 2. FONDO, MÉTRICAS Y NORMALIZACIÓN TONAL
# ==========================================

# %% [Segmentación del fondo]
def mascara_roi(img, mascara_relleno=None, umbral=UMBRAL_FONDO):
    """
    Devuelve la máscara booleana de la región radiográfica útil (ROI).

    La ROI es la envolvente convexa del área activa del sensor, intersecada con el
    complemento del relleno. Así quedan fuera el relleno añadido por
    `resize_con_padding` y las esquinas inactivas del sensor (el chaflán octogonal),
    y quedan dentro las zonas oscuras internas.

    La envolvente convexa es necesaria: inundar el fondo desde el borde parece
    equivalente, pero el espacio aéreo entre arcadas es casi negro y llega hasta el
    canto del sensor, de modo que la inundación se filtra por él y borra toda la
    banda interproximal, que sí forma parte de la imagen diagnóstica. El área
    activa del sensor es convexa, así que su envolvente la recupera entera.
    """
    h, w = img.shape[:2]
    util = (img > umbral).astype(np.uint8)
    if mascara_relleno is not None:
        util[mascara_relleno] = 0
    # Apertura previa: elimina motas sueltas de ruido que desplazarían la envolvente.
    util = cv2.morphologyEx(util, cv2.MORPH_OPEN, np.ones((CIERRE_FONDO, CIERRE_FONDO), np.uint8))

    contornos, _ = cv2.findContours(util, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = None
    if contornos:
        envolvente = cv2.convexHull(np.vstack(contornos))
        roi = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), envolvente, 1).astype(bool)
        if mascara_relleno is not None:
            roi &= ~mascara_relleno

    # Salvaguarda: si la heurística se come la imagen (radiografía muy subexpuesta)
    # se retrocede al relleno geométrico, que siempre es correcto.
    if roi is None or roi.mean() < ROI_MINIMA:
        roi = np.ones((h, w), bool) if mascara_relleno is None else ~mascara_relleno
    return roi


# %% [Métricas de calidad]
def sigma_ruido(img, roi):
    """Estimador rápido de la desviación típica del ruido (Immerkær, 1996),
    evaluado solo en el interior de la ROI para que los bordes del fondo no lo inflen."""
    respuesta = cv2.filter2D(img.astype(np.float32), -1, _KERNEL_RUIDO)
    interior = cv2.erode(roi.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if interior.sum() < 100:
        interior = roi
    return float(np.abs(respuesta[interior]).mean() * np.sqrt(np.pi / 2) / 6.0)


def metricas_calidad(img, roi):
    """Contraste RMS, entropía, nitidez y ruido medidos exclusivamente en la ROI."""
    valores = img[roi]
    laplaciano = cv2.Laplacian(img, cv2.CV_64F)
    return {
        'rms_contrast': float(valores.std()),
        'entropia': float(shannon_entropy(valores)),
        'nitidez': float(laplaciano[roi].var()),
        'sigma_ruido': sigma_ruido(img, roi),
        'roi_frac': float(roi.mean()),
    }


# %% [Normalización tonal]
def normalizar_tonal(img, roi, p_bajo=PERCENTIL_BAJO, p_alto=PERCENTIL_ALTO,
                     techo=TECHO_DIAGNOSTICO):
    """
    Estiramiento robusto por percentiles con rodilla en altas luces.

    El tramo [p_bajo, ancla_alta] de la ROI ocupa [0, techo] y concentra la
    información diagnóstica (esmalte, dentina, hueso marginal). El tramo
    (ancla_alta, max] se reparte en (techo, 255], reservando niveles para que las
    restauraciones metálicas conserven gradiente interno en vez de colapsar en un
    blanco plano.

    El ancla superior es `min(p_alto, max - MARGEN_ALTAS)`: el percentil por sí
    solo se satura en 255 en las imágenes con muchas restauraciones y anula la
    rodilla. Si aun así no queda cola de altas luces, el tramo diagnóstico ocupa
    todo [0, 255] para no desperdiciar rango.
    """
    valores = img[roi].astype(np.float32)
    bajo = float(np.percentile(valores, p_bajo))
    maximo = float(valores.max())
    alto = min(float(np.percentile(valores, p_alto)), maximo - MARGEN_ALTAS)
    if alto - bajo < 1.0:
        alto = bajo + 1.0

    x = np.arange(256, dtype=np.float32)
    if maximo > alto:
        lut = np.clip((x - bajo) / (alto - bajo), 0.0, 1.0) * techo
        altas = x > alto
        lut[altas] = techo + (x[altas] - alto) / (maximo - alto) * (255.0 - techo)
    else:
        # Sin cola de altas luces: estiramiento simple a rango completo.
        lut = np.clip((x - bajo) / max(maximo - bajo, 1.0), 0.0, 1.0) * 255.0
    return cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))


def mascara_altas_luces(img, roi, umbral=UMBRAL_ALTAS_LUCES):
    """Máscara suave (float 0-1) de restauraciones y otras estructuras radiopacas."""
    dura = ((img >= umbral) & roi).astype(np.uint8) * 255
    if dura.max() == 0:
        return None
    dura = cv2.dilate(dura, np.ones((DILATACION_ALTAS, DILATACION_ALTAS), np.uint8))
    suave = cv2.GaussianBlur(dura, (SUAVIZADO_ALTAS, SUAVIZADO_ALTAS), 0)
    return suave.astype(np.float32) / 255.0


def mezclar(img_filtrada, img_original, peso_mascara):
    """Devuelve img_filtrada recuperando img_original donde peso_mascara vale 1."""
    if peso_mascara is None:
        return img_filtrada
    alfa = peso_mascara * PESO_ALTAS_LUCES
    salida = img_filtrada.astype(np.float32) * (1 - alfa) + img_original.astype(np.float32) * alfa
    return np.clip(salida, 0, 255).astype(np.uint8)


# ==========================================
# 3. FILTROS DINÁMICOS
# ==========================================

# %% [Funciones de procesamiento]
def aplicar_filtros_dinamicos(img, roi, verbose=True):
    """
    Evalúa la imagen mediante ruido, contraste RMS y nitidez medidos en la ROI, y
    aplica filtros adaptativos protegiendo las altas luces en todos los casos.

    Se espera `img` ya normalizada tonalmente, de modo que los umbrales resulten
    comparables entre exámenes tomados con exposiciones distintas.
    """
    metricas = metricas_calidad(img, roi)
    img_procesada = img.copy()
    altas = mascara_altas_luces(img, roi)
    filtros_aplicados = []

    # Regla A: ruido elevado -> filtrado bilateral (preserva bordes).
    if metricas['sigma_ruido'] > UMBRAL_RUIDO_SIGMA:
        img_procesada = cv2.bilateralFilter(img_procesada, d=BILATERAL_D,
                                            sigmaColor=BILATERAL_SIGMA_COLOR,
                                            sigmaSpace=BILATERAL_SIGMA_SPACE)
        filtros_aplicados.append("Bilateral (Ruido)")

    # Regla B: bajo contraste -> CLAHE moderado y gamma adaptativa.
    # La activación es gradual: el peso crece linealmente desde 0 en el umbral
    # hasta 1 a RANGO_CONTRASTE por debajo. Con la activación binaria anterior,
    # dos radiografías con contraste casi idéntico (61,9 y 62,1) recibían
    # tratamientos opuestos, y las que quedaban justo bajo el umbral pagaban el
    # coste completo de la ecualización sin necesitarla.
    peso_clahe = float(np.clip((UMBRAL_CONTRASTE - metricas['rms_contrast']) / RANGO_CONTRASTE, 0.0, 1.0))
    if peso_clahe > 0:
        # Atenuación previa del ruido, en la misma proporción que la ecualización
        # que viene a continuación. CLAHE amplifica el ruido ya presente, así que
        # sin este paso la dentina de las radiografías de bajo contraste ---las que
        # reciben peso 1--- queda granulada. El filtro es bilateral y por tanto
        # preserva los bordes: la estructura anatómica medida cae un 3 % mientras
        # que la amplificación del grano baja de 2,9 a 2,0.
        suavizada = cv2.bilateralFilter(img_procesada, PRE_BILATERAL_D,
                                        PRE_BILATERAL_SIGMA_COLOR, PRE_BILATERAL_SIGMA_SPACE)
        img_procesada = np.clip(img_procesada.astype(np.float32) * (1.0 - peso_clahe) +
                                suavizada.astype(np.float32) * peso_clahe, 0, 255).astype(np.uint8)

        # El relleno se sustituye por la media de la ROI para que los tiles del
        # borde no estiren el negro del fondo hacia el gris.
        relleno = img_procesada.copy()
        relleno[~roi] = np.uint8(img_procesada[roi].mean())
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        ecualizada = clahe.apply(relleno)
        if peso_clahe < 1.0:
            ecualizada = np.clip(img_procesada.astype(np.float32) * (1.0 - peso_clahe) +
                                 ecualizada.astype(np.float32) * peso_clahe, 0, 255).astype(np.uint8)
        img_procesada = ecualizada

        # Gamma adaptativa: lleva la mediana de la ROI hacia GAMMA_MEDIANA_OBJETIVO
        # en lugar de aplicar un salto fijo idéntico para todas las imágenes.
        mediana = float(np.median(img_procesada[roi]))
        gamma = 1.0 if mediana <= 1 else np.log(mediana / 255.0) / np.log(
            GAMMA_MEDIANA_OBJETIVO / 255.0)
        gamma = float(np.clip(gamma, GAMMA_MIN, GAMMA_MAX))
        tabla = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                          for i in np.arange(256)]).astype("uint8")
        img_procesada = cv2.LUT(img_procesada, tabla)
        metricas['gamma'] = round(gamma, 3)
        metricas['peso_clahe'] = round(peso_clahe, 3)
        filtros_aplicados.append(f"CLAHE+Gamma (Contraste, w={peso_clahe:.2f}, g={gamma:.2f})")

    # Regla C: baja nitidez -> unsharp masking con supresión de halos.
    # Se recalcula la nitidez por si el filtro bilateral la redujo.
    nitidez_actual = cv2.Laplacian(img_procesada, cv2.CV_64F)[roi].var()
    if nitidez_actual < UMBRAL_NITIDEZ:
        previa = img_procesada.copy()
        desenfoque = cv2.GaussianBlur(previa, (0, 0), UNSHARP_SIGMA)
        realzada = cv2.addWeighted(previa, UNSHARP_PESO_ORIGINAL,
                                   desenfoque, UNSHARP_PESO_DESENFOQUE, 0)
        # Recorte al rango local de la imagen de entrada: impide el sobreimpulso
        # que rodeaba las restauraciones con un anillo claro y otro oscuro.
        nucleo = np.ones((HALO_KERNEL, HALO_KERNEL), np.uint8)
        img_procesada = np.clip(realzada, cv2.erode(previa, nucleo),
                                cv2.dilate(previa, nucleo)).astype(np.uint8)
        filtros_aplicados.append("Unsharp Mask (Nitidez)")

    # Protección de altas luces: en restauraciones y metal se recupera el tono
    # original, que es donde CLAHE y el realce producían el "quemado".
    img_procesada = mezclar(img_procesada, img, altas)

    if not filtros_aplicados:
        filtros_aplicados.append("Ninguno (Imagen óptima)")

    if verbose:
        print(f"Métricas ROI -> RMS: {metricas['rms_contrast']:.2f} | "
              f"Entropía: {metricas['entropia']:.2f} | Nitidez: {metricas['nitidez']:.2f} | "
              f"Sigma ruido: {metricas['sigma_ruido']:.2f} || "
              f"Filtros: {', '.join(filtros_aplicados)}")

    metricas['filtros'] = ', '.join(filtros_aplicados)
    return img_procesada, metricas


def resize_con_padding(img, target_size, devolver_mascara=False):
    """
    Redimensiona la imagen manteniendo la relación de aspecto original
    y agrega relleno (padding) negro para alcanzar el tamaño objetivo.

    Con `devolver_mascara=True` entrega también la máscara booleana del relleno,
    que es exacta por construcción y se usa como base de la segmentación del fondo.
    """
    h, w = img.shape[:2]
    th, tw = target_size

    # Calcular factor de escala manteniendo relación de aspecto
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Padding centrado (arriba, abajo, izquierda, derecha)
    top = (th - new_h) // 2
    bottom = th - new_h - top
    left = (tw - new_w) // 2
    right = tw - new_w - left

    salida = cv2.copyMakeBorder(resized_img, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=0)
    if not devolver_mascara:
        return salida

    relleno = np.ones((th, tw), bool)
    relleno[top:top + new_h, left:left + new_w] = False
    return salida, relleno


# ==========================================
# 4. HISTOGRAM MATCHING ENMASCARADO
# ==========================================
def cdf_roi(img, roi):
    """Función de distribución acumulada de los niveles de gris dentro de la ROI."""
    histograma = np.bincount(img[roi].ravel(), minlength=256).astype(np.float64)
    return np.cumsum(histograma) / max(histograma.sum(), EPSILON)


def limitar_ganancia(lut, tope=TOPE_GANANCIA):
    """
    Acota la pendiente de una LUT redistribuyendo el exceso, sin perder recorrido.

    `tope` se expresa en múltiplos de la ganancia media: como una LUT que recorre
    los 256 niveles tiene pendiente media 1, un tope de 2,0 significa que ningún
    nivel de entrada puede estirarse más del doble de lo que le correspondería.
    El exceso recortado se reparte entre los tramos con holgura, en proporción a
    ella, de manera que la suma de pendientes -y por tanto el nivel máximo de
    salida- se conserva. Es el mismo mecanismo del límite de recorte de CLAHE
    (Zuiderveld, 1994), aplicado aquí a la LUT global en lugar de a los
    histogramas locales.
    """
    pendientes = np.diff(lut).astype(np.float64)
    for _ in range(4):
        exceso = float(np.maximum(pendientes - tope, 0.0).sum())
        if exceso <= EPSILON:
            break
        pendientes = np.minimum(pendientes, tope)
        holgura = tope - pendientes
        capacidad = float(holgura.sum())
        if capacidad <= EPSILON:
            break
        pendientes += holgura * min(exceso / capacidad, 1.0)
    return np.concatenate([[lut[0]], lut[0] + np.cumsum(pendientes)])


def emparejar_histograma(img, roi, cdf_referencia, fuerza=FUERZA_HISTOGRAMA,
                         techo=TECHO_DIAGNOSTICO, tope=TOPE_GANANCIA):
    """
    Histogram matching calculado solo con píxeles de ROI, atenuado hacia la
    identidad y con el tramo de altas luces anclado.

    Tres correcciones respecto de `skimage.exposure.match_histograms` sobre la
    imagen completa:

    1. CDF restringida a la ROI. Antes, la fracción de relleno negro (33 % de
       media, hasta 36 %) entraba en la CDF; cuando superaba la de la referencia,
       el nivel 0 se remapeaba a gris (hasta 11/255 en la cohorte) y el fondo
       dejaba de ser negro.
    2. Mezcla con la identidad según `fuerza`, para no imponer la distribución de
       una única radiografía a toda la cohorte.
    3. Anclaje del tramo por encima del techo diagnóstico. El ajuste por cuantiles
       hundía el interior de las restauraciones hacia el gris medio mientras los
       píxeles saturados del sensor permanecían en 255, dejando el metal como una
       mancha gris rodeada de un anillo blanco. Aquí ese tramo se sustituye por una
       rampa continua desde lut[techo] hasta 255, de modo que la curva no presenta
       ningún escalón y la restauración conserva su gradiente interno.
    """
    if fuerza <= 0:
        return img
    origen = cdf_roi(img, roi)
    # Mapeo por cuantiles: para cada nivel v se busca el nivel de la referencia
    # cuyo cuantil acumulado iguala al de v.
    destino = np.searchsorted(cdf_referencia, origen, side='left').astype(np.float32)
    lut = (1.0 - fuerza) * np.arange(256, dtype=np.float32) + fuerza * destino
    lut = np.maximum.accumulate(lut)  # garantiza monotonía (no invierte densidades)
    # Rampa de altas luces: arranca en el último nivel diagnóstico para que la
    # curva sea continua también en el empalme con el techo.
    lut[techo:] = np.linspace(lut[techo - 1], 255.0, 256 - techo)
    # Tope de ganancia: evita que el ajuste por cuantiles posterice el esmalte.
    if tope is not None:
        lut = limitar_ganancia(lut, tope)
    return cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))


def preparar_referencia(ruta_referencia, target_size=TARGET_SIZE):
    """Carga la imagen de referencia (gold standard), le aplica el mismo
    redimensionamiento y normalización tonal que al resto, y devuelve la tupla
    (imagen_referencia, cdf_de_su_ROI)."""
    ref_img = cv2.imread(ruta_referencia, cv2.IMREAD_GRAYSCALE)
    if ref_img is None:
        raise ValueError(f"No se pudo cargar la imagen de referencia: {ruta_referencia}")
    ref_img, relleno = resize_con_padding(ref_img, target_size, devolver_mascara=True)
    roi = mascara_roi(ref_img, relleno)
    ref_norm = normalizar_tonal(ref_img, roi)
    ref_norm[~roi] = 0
    return ref_norm, cdf_roi(ref_norm, roi)


# ==========================================
# 5. PREPROCESAMIENTO POR IMAGEN Y POR SERIE
# ==========================================
def preprocesar_imagen(img_path, referencia, target_size=TARGET_SIZE, verbose=True,
                       fuerza_histograma=FUERZA_HISTOGRAMA):
    """
    Carga, redimensiona, normaliza el contraste y aplica histogram matching.

    `referencia` es la tupla (imagen_referencia, cdf_roi) que devuelve
    `preparar_referencia`.
    """
    _, cdf_referencia = referencia

    # 1. Cargar imagen en escala de grises
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"No se pudo cargar la imagen: {img_path}")

    # 2. Estandarización de tamaño y resolución
    img_resized, relleno = resize_con_padding(img, target_size, devolver_mascara=True)

    # 3. Segmentación del fondo: todo lo que sigue se mide y se aplica sobre la ROI
    roi = mascara_roi(img_resized, relleno)

    # 4. Normalización tonal robusta con rodilla en altas luces
    img_norm = normalizar_tonal(img_resized, roi)

    # 5. Pipeline adaptativo (umbrales comparables porque la imagen ya está normalizada)
    img_adaptativa, metricas = aplicar_filtros_dinamicos(img_norm, roi, verbose=verbose)

    # 6. Ajuste de histograma enmascarado y atenuado respecto de la referencia
    img_matched = emparejar_histograma(img_adaptativa, roi, cdf_referencia, fuerza_histograma)

    # 7. Fondo a negro puro: ninguna transformación tonal puede volverlo gris
    img_final = img_matched.copy()
    img_final[~roi] = 0

    # 8. Versión en negativo, conservando el fondo en negro
    img_negativa = 255 - img_final
    img_negativa[~roi] = 0

    metricas['pad_media'] = float(img_final[~roi].mean()) if (~roi).any() else 0.0
    return img_final, img_negativa, metricas


def crear_lienzos_bitewing(rutas_imagenes, referencia, target_size=TARGET_SIZE, verbose=True,
                           fuerza_histograma=FUERZA_HISTOGRAMA):
    """Genera los lienzos 1x4 y 2x2 en versión normal y negativa.

    Orden esperado de las imágenes: 1 = molar derecho, 2 = premolar derecho,
    3 = premolar izquierdo, 4 = molar izquierdo.
    """
    resultados = [preprocesar_imagen(ruta, referencia, target_size, verbose, fuerza_histograma)
                  for ruta in rutas_imagenes]
    vistas_normales = [res[0] for res in resultados]
    vistas_negativas = [res[1] for res in resultados]
    metricas_serie = [res[2] for res in resultados]

    # Composición 1x4
    lienzo_1x4 = np.hstack(vistas_normales)
    lienzo_1x4_neg = np.hstack(vistas_negativas)

    # Composición 2x2
    fila_superior = np.hstack((vistas_normales[0], vistas_normales[1]))  # Der [Molar, Premolar]
    fila_inferior = np.hstack((vistas_normales[2], vistas_normales[3]))  # Izq [Premolar, Molar]
    lienzo_2x2 = np.vstack((fila_superior, fila_inferior))

    fila_superior_neg = np.hstack((vistas_negativas[0], vistas_negativas[1]))
    fila_inferior_neg = np.hstack((vistas_negativas[2], vistas_negativas[3]))
    lienzo_2x2_neg = np.vstack((fila_superior_neg, fila_inferior_neg))

    return (vistas_normales, vistas_negativas, lienzo_1x4, lienzo_2x2,
            lienzo_1x4_neg, lienzo_2x2_neg, metricas_serie)


# ==========================================
# 6. PROCESAMIENTO POR LOTES
# ==========================================
def procesar_dataset(ruta_base_entrada, ruta_base_salida, ruta_referencia, extension='.jpg',
                     target_size=TARGET_SIZE, verbose=True, fuerza_histograma=FUERZA_HISTOGRAMA):
    """
    Recorre la carpeta de entrada, busca las 4 imágenes por subcarpeta (1..4),
    compone los lienzos y los guarda en la carpeta de salida.
    """
    if not os.path.exists(ruta_base_entrada):
        raise FileNotFoundError(f"La carpeta de entrada no existe: {ruta_base_entrada}")

    subcarpetas = ['lienzos_1x4', 'lienzos_2x2', 'lienzos_1x4_neg', 'lienzos_2x2_neg',
                   'individuales', 'individuales_neg']
    rutas = {nombre: os.path.join(ruta_base_salida, nombre) for nombre in subcarpetas}
    for ruta in rutas.values():
        os.makedirs(ruta, exist_ok=True)

    # Referencia estandarizada con la misma normalización tonal, para que la meta
    # del histogram matching sea consistente y su CDF excluya el relleno.
    referencia = preparar_referencia(ruta_referencia, target_size)

    carpetas_pacientes = sorted(d for d in os.listdir(ruta_base_entrada)
                                if os.path.isdir(os.path.join(ruta_base_entrada, d)))

    procesados_exitosamente = 0
    todas_las_metricas = []
    carpetas_excluidas = []

    for carpeta in carpetas_pacientes:
        ruta_carpeta_paciente = os.path.join(ruta_base_entrada, carpeta)
        rutas_serie = [os.path.join(ruta_carpeta_paciente, f'{i}{extension}') for i in range(1, 5)]

        if carpeta in EXCLUSIONES_MANUALES:
            print(f"Advertencia: la carpeta {carpeta} se excluye ({EXCLUSIONES_MANUALES[carpeta]}).")
            carpetas_excluidas.append({'carpeta': carpeta, 'motivo': EXCLUSIONES_MANUALES[carpeta]})
        # Solo se procesan series completas (4 imágenes)
        elif all(os.path.exists(ruta) for ruta in rutas_serie):
            try:
                (vistas_normales, vistas_negativas, lienzo_1x4, lienzo_2x2,
                 lienzo_1x4_neg, lienzo_2x2_neg, metricas_serie) = crear_lienzos_bitewing(
                    rutas_serie, referencia, target_size, verbose, fuerza_histograma)

                cv2.imwrite(os.path.join(rutas['lienzos_1x4'], f"{carpeta}_1x4{extension}"), lienzo_1x4)
                cv2.imwrite(os.path.join(rutas['lienzos_2x2'], f"{carpeta}_2x2{extension}"), lienzo_2x2)
                cv2.imwrite(os.path.join(rutas['lienzos_1x4_neg'], f"{carpeta}_1x4_neg{extension}"), lienzo_1x4_neg)
                cv2.imwrite(os.path.join(rutas['lienzos_2x2_neg'], f"{carpeta}_2x2_neg{extension}"), lienzo_2x2_neg)

                for idx in range(4):
                    cv2.imwrite(os.path.join(rutas['individuales'], f"{carpeta}_{idx+1}{extension}"),
                                vistas_normales[idx])
                    cv2.imwrite(os.path.join(rutas['individuales_neg'], f"{carpeta}_{idx+1}_neg{extension}"),
                                vistas_negativas[idx])

                    metrica = metricas_serie[idx].copy()
                    metrica['carpeta'] = carpeta
                    metrica['imagen'] = f"{idx+1}"
                    todas_las_metricas.append(metrica)

                procesados_exitosamente += 1
                if procesados_exitosamente % 50 == 0:
                    print(f"Procesadas {procesados_exitosamente} series...")

            except Exception as e:
                print(f"Error procesando la carpeta {carpeta}: {e}")
                carpetas_excluidas.append({'carpeta': carpeta, 'motivo': f'error: {e}'})
        else:
            faltantes = [os.path.basename(r) for r in rutas_serie if not os.path.exists(r)]
            print(f"Advertencia: Faltan imágenes en la carpeta {carpeta} ({', '.join(faltantes)}). Se omitirá.")
            carpetas_excluidas.append({'carpeta': carpeta, 'motivo': f"faltan: {', '.join(faltantes)}"})

    if carpetas_excluidas:
        ruta_log = os.path.join(ruta_base_salida, 'carpetas_excluidas.json')
        with open(ruta_log, 'w', encoding='utf-8') as f:
            json.dump(carpetas_excluidas, f, indent=2, ensure_ascii=False)
        print(f"\n[!] {len(carpetas_excluidas)} carpetas excluidas. Detalle en: {ruta_log}")

    guardar_metricas(todas_las_metricas, ruta_base_salida)
    guardar_parametros(ruta_base_salida, ruta_referencia, target_size, fuerza_histograma)

    print(f"\nProceso finalizado. Total de series procesadas y guardadas: {procesados_exitosamente}")
    return todas_las_metricas


def guardar_metricas(metricas, ruta_salida):
    """Guarda las métricas de calidad por imagen en CSV (trazabilidad de los filtros)."""
    if not metricas:
        return
    ruta_csv = os.path.join(ruta_salida, 'metricas_calidad.csv')
    campos = ['carpeta', 'imagen', 'rms_contrast', 'entropia', 'nitidez', 'sigma_ruido',
              'roi_frac', 'peso_clahe', 'gamma', 'pad_media', 'filtros']
    with open(ruta_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=campos, extrasaction='ignore')
        writer.writeheader()
        for fila in metricas:
            writer.writerow({campo: fila.get(campo, '') for campo in campos})
    print(f"Métricas por imagen guardadas en: {ruta_csv}")


def guardar_parametros(ruta_salida, ruta_referencia, target_size,
                       fuerza_histograma=FUERZA_HISTOGRAMA):
    """Registra los parámetros usados en la ejecución."""
    parametros = {
        'target_size': list(target_size),
        'referencia': os.path.basename(ruta_referencia),
        'metricas_medidas_en': 'ROI (excluye relleno y esquinas inactivas del sensor)',
        'fondo': {'umbral': UMBRAL_FONDO, 'cierre': CIERRE_FONDO, 'roi_minima': ROI_MINIMA},
        'normalizacion_tonal': {'percentil_bajo': PERCENTIL_BAJO,
                                'percentil_alto': PERCENTIL_ALTO,
                                'techo_diagnostico': TECHO_DIAGNOSTICO},
        'umbral_sigma_ruido': UMBRAL_RUIDO_SIGMA,
        'umbral_contraste_rms': UMBRAL_CONTRASTE,
        'umbral_varianza_laplaciano': UMBRAL_NITIDEZ,
        'bilateral': {'d': BILATERAL_D, 'sigmaColor': BILATERAL_SIGMA_COLOR,
                      'sigmaSpace': BILATERAL_SIGMA_SPACE},
        'clahe': {'clipLimit': CLAHE_CLIP_LIMIT, 'tileGridSize': list(CLAHE_TILE_GRID),
                  'activacion': 'gradual', 'rango_contraste': RANGO_CONTRASTE,
                  'atenuacion_previa': {'d': PRE_BILATERAL_D,
                                        'sigmaColor': PRE_BILATERAL_SIGMA_COLOR,
                                        'sigmaSpace': PRE_BILATERAL_SIGMA_SPACE},
                  'gamma_mediana_objetivo': GAMMA_MEDIANA_OBJETIVO,
                  'gamma_rango': [GAMMA_MIN, GAMMA_MAX]},
        'unsharp': {'sigma': UNSHARP_SIGMA, 'peso_original': UNSHARP_PESO_ORIGINAL,
                    'peso_desenfoque': UNSHARP_PESO_DESENFOQUE, 'halo_kernel': HALO_KERNEL},
        'altas_luces': {'umbral': UMBRAL_ALTAS_LUCES, 'dilatacion': DILATACION_ALTAS,
                        'suavizado': SUAVIZADO_ALTAS, 'peso': PESO_ALTAS_LUCES},
        'histogram_matching': {'fuerza': fuerza_histograma, 'cdf': 'solo ROI',
                               'tope_ganancia': TOPE_GANANCIA,
                               'rampa_altas_luces': TECHO_DIAGNOSTICO},
    }
    with open(os.path.join(ruta_salida, 'parametros_preprocesamiento.json'), 'w', encoding='utf-8') as f:
        json.dump(parametros, f, indent=2, ensure_ascii=False)


# %% [Visualización de métricas]
def visualizar_metricas(metricas, ruta_figura=None):
    """
    Genera histogramas de contraste RMS, entropía, nitidez y ruido con sus umbrales.
    """
    if not metricas:
        print("No hay métricas para visualizar.")
        return

    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(metricas)

    print("=== Estadísticos Básicos de las Métricas (ROI) ===")
    print(df[['rms_contrast', 'entropia', 'nitidez', 'sigma_ruido']].describe().round(2))
    print("==================================================")

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle('Distribución de Métricas Heurísticas por Imagen (medidas en la ROI)', fontsize=16)

    paneles = [
        ('rms_contrast', UMBRAL_CONTRASTE, 'skyblue', 'Contraste RMS', 'Valor RMS'),
        ('entropia', None, 'lightgreen', 'Entropía de Shannon', 'Valor de Entropía'),
        ('nitidez', UMBRAL_NITIDEZ, 'salmon', 'Nitidez (Laplaciano)', 'Valor de Nitidez'),
        ('sigma_ruido', UMBRAL_RUIDO_SIGMA, 'khaki', 'Ruido (Immerkær)', 'Sigma estimado'),
    ]
    for ax, (col, umbral, color, titulo, xlabel) in zip(axes, paneles):
        ax.hist(df[col], bins=30, color=color, edgecolor='black', alpha=0.7)
        if umbral is not None:
            ax.axvline(x=umbral, color='red', linestyle='--', label=f'Umbral ({umbral})')
            ax.legend()
        ax.set_title(titulo)
        ax.set_xlabel(xlabel)

    plt.tight_layout()
    if ruta_figura:
        plt.savefig(ruta_figura, dpi=300)
        print(f"Figura guardada en: {ruta_figura}")
    else:
        plt.show()


# ==========================================
# 7. EJECUCIÓN DEL SCRIPT
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Preprocesamiento de series bitewing bilaterales.")
    parser.add_argument('--entrada', required=True,
                        help="Carpeta con subcarpetas por examen (001, 002, ...) con 1..4.jpg")
    parser.add_argument('--salida', required=True, help="Carpeta de salida")
    parser.add_argument('--referencia', required=True,
                        help="Imagen de referencia para histogram matching")
    parser.add_argument('--extension', default='.jpg')
    parser.add_argument('--fuerza-histograma', type=float, default=FUERZA_HISTOGRAMA,
                        help="Intensidad del histogram matching: 0 lo desactiva, "
                             "1 equivale al ajuste completo de la versión anterior")
    parser.add_argument('--silencioso', action='store_true', help="No imprimir métricas por imagen")
    parser.add_argument('--figura', action='store_true', help="Guardar histograma de métricas en la salida")
    args = parser.parse_args()

    metricas = procesar_dataset(args.entrada, args.salida, args.referencia, args.extension,
                                verbose=not args.silencioso,
                                fuerza_histograma=args.fuerza_histograma)
    if args.figura:
        visualizar_metricas(metricas, os.path.join(args.salida, 'metricas_filtros_dinamicos.png'))


if __name__ == "__main__":
    main()
