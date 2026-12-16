# Border AI

**Triaje primario de neumonía bacteriana en radiografías de tórax con inteligencia artificial de borde para establecimientos rurales de atención primaria**

Tesis de Maestría en Ingeniería de Sistemas e Informática · Universidad Nacional Mayor de San Marcos, Unidad de Posgrado de la Facultad de Sistemas e Informática
**Autor:** Johann Gerardo Miranda Cárdenas · **Asesor:** Dr. Luis Antonio Bravo Roldán · Lima, 2026

> **Estado del proyecto:** avance hasta el Capítulo III (Metodología). Aún no hay resultados experimentales; los valores de desempeño se reportarán al ejecutar el diseño descrito abajo.

---

## 1. El problema

La neumonía bacteriana necesita antibióticos de inmediato, pero en los establecimientos rurales del primer nivel de atención del Perú se dan tres brechas a la vez:

1. **No hay radiólogo** cuando se toma la placa, así que la lectura llega tarde.
2. **El laboratorio atiende las muestras sin prioridad clínica.**
3. **La conectividad es limitada**, y las políticas de seguridad de la información impiden usar IA en la nube.

El resultado es una cadena lenta (radiografía, espera de lectura, laboratorio sin priorizar) que retrasa el tratamiento de los casos bacterianos.

La literatura agrava el panorama. Distinguir neumonía bacteriana de viral con redes neuronales es la tarea difícil: cuando se controla la fuga de datos o se usan etiquetas confirmadas por laboratorio, el AUC cae a **0,76–0,92**, lejos del 97–100 % de los estudios que no separan por paciente. Además, casi ningún trabajo mide latencia, energía o temperatura en hardware de bajo costo, ni integra el modelo a un flujo clínico real.

## 2. La propuesta

**Border AI** es un sistema de triaje que se ejecuta en un dispositivo de borde junto a la estación de Rayos-X, **sin conexión a la nube**. Estima la probabilidad de neumonía bacteriana o viral para que el laboratorio analice primero los casos sospechosos, mientras el médico confirma o corrige el resultado.

![Pipeline de Border AI: de la imagen al gobierno de datos](figuras/fig_pipeline.png)
*Figura 1. Las cinco etapas del pipeline, desde los datos hasta el gobierno del repositorio validado.*

## 3. Objetivos e hipótesis

**Objetivo general:** desarrollar Border AI para priorizar oportunamente el análisis de laboratorio de los casos con sospecha de neumonía bacteriana en estaciones de Rayos-X rurales.

| Objetivo específico | Tipo | Se evalúa con |
|---|---|---|
| **OE1** Diseñar la arquitectura del pipeline | Proposición P1 | Revisión de expertos |
| **OE2** Curar un conjunto con diagnóstico confirmado | Proposición P2 | Consenso de especialistas |
| **OE3** Comparar 5 modelos según su sensibilidad bacteriana | **Hipótesis H1** | Friedman y Q de Cochran |
| **OE4** Evaluar todas las configuraciones (arquitectura × preprocesamiento × dispositivo) | Criterio CE1 | Benchmarking censal |
| **OE5** Relacionar sensibilidad y recursos de hardware | **Hipótesis H2** | Correlación de Spearman |
| **OE6** Elegir la configuración óptima (S1) y la robusta (S2) | Criterio CE2 | Pareto + TOPSIS/AHP, W de Kendall > 0,95 |
| **OE7** Validar S1 y S2 frente al especialista | **Hipótesis H3** | Kappa de Cohen |

Todas las pruebas usan α = 0,05.

![Modelo conceptual de la investigación](figuras/fig_modelo_conceptual.png)
*Figura 2. Modelo conceptual: entradas, el artefacto Border AI y las variables dependientes que contrastan H1, H2 y H3.*

## 4. Datos

Se usa el conjunto público de **Kermany et al. (2018)**, distribuido en Kaggle como *Chest X-Ray Images (Pneumonia)* (licencia CC BY 4.0). Son radiografías anteroposteriores de niños de 1 a 5 años del Guangzhou Women and Children's Medical Center, con diagnóstico asignado por dos médicos expertos y un tercero que revisó el conjunto de evaluación.

La clase etiológica no está en la carpeta sino en el nombre del archivo (`person[id]_bacteria_[n].jpeg`, `person[id]_virus_[n].jpeg`); de ahí salen las tres clases y el identificador de paciente.

![Muestras del dataset por clase](figuras/fig_muestras_dataset.png)
*Figura 3. Radiografías del conjunto, cuatro por clase. La bacteriana tiende a mostrar una opacidad densa y localizada; la viral, un velo tenue y difuso en ambos pulmones.*

![Distribución de clases y partición original](figuras/fig_distribucion_clases.png)
*Figura 4. (a) La clase bacteriana es casi la mitad del conjunto. (b) La partición original de Kaggle tiene solo 16 imágenes de validación, ninguna viral, y no garantiza la separación por paciente; por eso se reparticiona.*

| Clase | Imágenes | Proporción |
|---|---:|---:|
| Normal | 1 583 | 27,0 % |
| Neumonía bacteriana | 2 780 | 47,5 % |
| Neumonía viral | 1 493 | 25,5 % |
| **Total** | **5 856** | 100 % |

Las imágenes tienen tamaños muy distintos (de unos 400 a más de 2 500 píxeles de ancho), por lo que todas se llevan a una entrada común de 224 × 224.

![Resoluciones originales](figuras/fig_resoluciones.png)
*Figura 5. Ancho y alto de una muestra aleatoria de 150 imágenes, frente al tamaño de entrada del modelo.*

**Limitación declarada:** el conjunto es pediátrico, de un solo centro y sin confirmación microbiológica caso por caso. Esta limitación de validez externa se aborda en OE7 con radiografías institucionales.

## 5. Método

**Enfoque cuantitativo**, bajo la **ciencia del diseño (DSRM)** con evaluación FEDS, y el trabajo con datos organizado en las seis fases de **CRISP-DM**. Investigación aplicada y tecnológica; el diseño es **experimental computacional de medidas repetidas** (pareado), ampliado a un **factorial completo** para OE4.

### 5.1 Modelos comparados

| Código | Modelo | Principio | Parámetros | Salida |
|---|---|---|---:|---|
| M1 | VGG-16 | Convoluciones 3 × 3 en secuencia | ≈ 138 M | 3 clases |
| M2 | ResNet-50 (referencia) | Bloques residuales | ≈ 25,6 M | 3 clases |
| M3 | EfficientNet-B0 | Escalado compuesto, convoluciones separables | ≈ 5,3 M | 3 clases |
| M4 | Híbrido CNN-ViT (R50 + ViT-B/16) | Rasgos locales + autoatención global | ≈ 98 M | 3 clases |
| M5 | Autoencoder convolucional de una clase (AE-NB) | Error de reconstrucción alto = «no bacteriana» | por definir | 2 clases |

Se eligieron por representatividad en los antecedentes, heterogeneidad del sesgo inductivo, rango de complejidad (de ~5 a ~138 M de parámetros, útil para H2) y disponibilidad de pesos abiertos. Como M5 es binario, los cinco se comparan en la **decisión de triaje** (bacteriana frente a no bacteriana).

### 5.2 Procedimiento experimental

1. **Control de calidad.** Un script inventaría cada archivo (clase, paciente, legibilidad, duplicados por hash, dimensiones).
2. **Partición por paciente.** 80 % desarrollo y 20 % prueba reservada, estratificado por clase. En desarrollo, validación cruzada por grupos de 5 particiones repetida 2 veces, lo que da **N = 10 bloques**; el 15 % de cada entrenamiento queda para calibración.
3. **Preprocesamiento base** (igual para todos): escala de grises, rango [0, 1], 224 × 224 y normalización de ImageNet. Aumento moderado (±10° de rotación, ±10 % de escala, brillo y contraste), **sin volteos horizontales** porque alteran la anatomía. CLAHE, filtrado de ruido y segmentación pulmonar son el factor del diseño factorial de OE4.
4. **Entrenamiento.** M1–M4 con pesos de ImageNet, Adam (lr = 1 × 10⁻⁴), lotes de 32, hasta 50 épocas con detención temprana (paciencia 7) y entropía cruzada ponderada por clase. M5 se entrena desde cero solo con radiografías bacterianas.
5. **Calibración y umbral.** Escalamiento de temperatura y umbral que maximiza la especificidad sujeto a **sensibilidad ≥ 0,90**. El umbral se fija antes de ver la prueba y no se reajusta.
6. **Evaluación y explicabilidad.** Métricas en los 10 bloques y en la prueba reservada; mapas Grad-CAM (M1–M4) y mapa de error de reconstrucción (M5) para revisión del especialista.

![Ejemplo de preprocesamiento](figuras/fig_preprocesamiento.png)
*Figura 6. Ejemplo ilustrativo de las técnicas de preprocesamiento sobre una radiografía bacteriana del conjunto.*

### 5.3 Métrica principal: sensibilidad bacteriana

En el triaje los errores no cuestan lo mismo. Un **falso positivo** solo adelanta una muestra en la cola del laboratorio; un **falso negativo** deja a un paciente bacteriano sin el antibiótico que necesita. Por eso la métrica principal es la sensibilidad para la clase bacteriana, con un mínimo de **S ≥ 0,90**. El **F1 bacteriano** y la **matriz de confusión** sirven de control, porque un modelo que marque todo como bacteriano tendría sensibilidad 1 pero saturaría el laboratorio. Se reportan además especificidad, VPP y AUC-ROC, con intervalos de Wilson al 95 %.

### 5.4 Contraste de hipótesis

| Hipótesis | Datos | Prueba | Post hoc / efecto |
|---|---|---|---|
| H1 por partición | S y F1 de 5 modelos en 10 bloques | Friedman (χ², 4 gl) | Nemenyi (diagrama CD), Wilcoxon-Holm frente a M2; W de Kendall |
| H1 por imagen | Detección 0/1 de cada caso bacteriano en la prueba reservada | Q de Cochran | McNemar con corrección de Holm |
| H2 | Sensibilidad frente a latencia, energía y temperatura por configuración | Spearman | ρ con IC 95 % |
| H3 | Diagnóstico de S1/S2 frente al especialista | Kappa de Cohen | Escala de Landis y Koch |
| CE2 | Ordenamientos del protocolo multicriterio | W de Kendall | Éxito si W > 0,95 |

### 5.5 Hardware, selección y validación clínica

Cada configuración se exporta a formato portable y se ejecuta en el dispositivo de borde para medir **latencia** (mediana y p95), **potencia y energía por inferencia** y **temperatura máxima** (OE4). Sobre esa matriz se prueba H2 (OE5). Luego se descartan las configuraciones con S < 0,90, se calcula el frente de Pareto y se ordena con **TOPSIS** usando pesos **AHP** de especialistas: **S1** es la no dominada de mayor sensibilidad y **S2** la de mayor coeficiente de cercanía (OE6). Por último, S1 y S2 se comparan con el especialista en radiografías institucionales (OE7).

## 6. Herramientas

Python · PyTorch · timm · scikit-learn · SciPy · statsmodels · scikit-posthocs · OpenCV · ONNX (cuantización FP16/INT8 en el borde).

## 7. Ética y reporte

La fase experimental usa datos públicos y anonimizados. La validación clínica (OE7) se someterá a un comité de ética registrado, conforme a las normas del Ministerio de Salud; las imágenes se seudonimizan en el dispositivo y no salen de la intranet. El informe seguirá **STARD-AI**, **TRIPOD+AI** y **CLAIM**, y el código, las particiones por paciente y las configuraciones se versionan para que el experimento sea reproducible.

## 8. Pendientes

- [ ] Definir el dispositivo o dispositivos de borde del diseño factorial.
- [ ] Confirmar recuentos definitivos y número de pacientes por clase con el script de control de calidad.
- [ ] Fijar la arquitectura y el número de parámetros del AE-NB (M5).
- [ ] Ejecutar experimentos y completar Resultados, Discusión y Conclusiones.

## Referencia del conjunto de datos

Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.e9. Datos: Mooney, P. (2018). *Chest X-Ray Images (Pneumonia)*, Kaggle. Licencia CC BY 4.0.
