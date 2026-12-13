# Pulso — monitoreo de bienestar de la frecuencia cardíaca

App para Android e iOS que lee la frecuencia que un wearable publica por el perfil Bluetooth estándar, la compara con límites que elige la persona y con un autoencoder liviano, y guarda alertas en el teléfono.

**Pulso no es un dispositivo médico.** No diagnostica, no trata y no reemplaza a un profesional de salud. El aviso completo está en [docs/aviso-bienestar.md](docs/aviso-bienestar.md) y en la primera pantalla de la app.

El repositorio sigue bajo GPLv3 (`LICENSE` no se modificó). Antes de publicar en tiendas, lee [docs/licencia-tiendas.md](docs/licencia-tiendas.md).

## Arquitectura

```
Banda / reloj con Heart Rate Service 0x180D
        │  característica 0x2A37 (lpm, RR en 1/1024 s)
        ▼
App Flutter (mobile/) ── simulador BLE integrado
        │
        ├── reglas de bienestar (límites de lpm, RMSSD, histéresis, pérdida de señal)
        ├── autoencoder de ritmo (ventana de RR o, si no hay RR, ventana de lpm)
        └── alertas locales + historial en el teléfono

Health Connect / HealthKit  →  historial ya sincronizado (no es tiempo real)
Tira de ECG de una derivación  →  módulo opcional (latido a 140 puntos)
```

| Pieza | Dónde |
| --- | --- |
| Notebooks originales (con el arreglo de la clase 5) | `ml/notebooks/` |
| Entrenamiento ECG5000 y de ritmo | `ml/ecg/`, `ml/rhythm/` |
| Modelos TFLite, pesos y umbrales | `ml/models/` y `mobile/assets/models/` |
| App | `mobile/` |
| Documentación | `docs/` |

El detalle está en [docs/arquitectura.md](docs/arquitectura.md).

ECG5000 son latidos sueltos de 140 puntos, de un solo registro de insuficiencia cardíaca, **sin tiempo**. No se pueden convertir en lpm. El autoencoder de ECG queda solo para importar una tira ya segmentada o una señal de una derivación. El motor de todos los días usa lpm y, cuando el sensor los manda, intervalos RR: eso es lo que de verdad transmite el perfil 0x2A37.

No se integran SDK de marca (Samsung, Huawei, Garmin, Polar). Si el reloj no anuncia 0x180D, la vía es el historial de salud del teléfono.

## Datos de ECG5000

Los CSV de `data/` no son la partición oficial:

| Archivo | Filas | Únicas (6 decimales) | Copias extra |
| --- | ---: | ---: | ---: |
| `data/ECG5000_train.csv` | 7600 | 4737 | 2863 |
| `data/ECG5000_test.csv` | 1900 | 1738 | 162 |

Hay **1475** filas únicas presentes en train y en test. La unión tiene 5000 filas únicas. Cada una coincide con un latido del archivo UCR (`ECG5000/`) con distancia L2 mediana ~1.4e-4 y la misma etiqueta: es el mismo conjunto, reexportado y repartido con fuga.

La partición oficial (`ECG5000_TRAIN.txt` 500, `ECG5000_TEST.txt` 4500) **no se solapa**. El modelo publicado se entrena con esa partición. El informe está en `ml/reports/ecg5000_audit.json`.

## Modelos publicados

Umbral de ECG: media + 1 desviación del MAE en normales de validación (no en el test). Umbral de ritmo: media + 2 desviaciones, para no disparar tantas alertas en vivo. La app puede usar media + 1 desviación desde Ajustes (“Modelo más sensible”).

### ECG5000 (10 484 parámetros, arquitectura 140-32-16-8-16-32-140)

Entrenado solo con latidos normales del train oficial (234 ajuste, 58 validación). Umbral publicado **0.086**. En el test oficial (4500 latidos):

| Clase | n | Resultado |
| --- | ---: | --- |
| 1 normal | 2627 | especificidad 90.0 % |
| 2 R-on-T | 1590 | sensibilidad 99.9 % |
| 3 PVC | 86 | sensibilidad 95.3 % |
| 4 supraventricular | 175 | sensibilidad 100 % |
| 5 no clasificado | 22 | sensibilidad **90.9 %** |

AUROC normal contra el resto: **0.983**. El bug de los notebooks evaluaba la clase 5 con las predicciones de la clase 3 y habría informado **95.3 %** en lugar de 90.9 %. El train oficial tiene pocos latidos normales; el número no es un desempeño clínico. TFLite coincide con Keras (delta máxima ~3e-7).

### Ritmo, MIT-BIH Arrhythmia (anotaciones; sin descargar la onda)

Ventanas de 24 intervalos RR y, por separado, 30 segundos de lpm instantáneo a 1 Hz. Partición por registro. Normal = símbolos N/L/R. El resto de latidos marca la ventana como anómala. 0 descargas fallidas.

| Modelo | Train / val / test normal / test anómalo | AUROC | Sensibilidad (media+2σ) | Especificidad |
| --- | --- | ---: | ---: | ---: |
| RR (1088 parámetros) | 1406 / 342 / 499 / 2368 | 0.923 | 42.5 % | 99.6 % |
| lpm (mismo tamaño de red, ventana 30) | 924 / 259 / 286 / 1093 | 0.982 | 90.8 % | 93.7 % |

El umbral conservador del modelo RR deja pasar muchas ventanas anómalas: prioriza no alarmar. Las reglas de lpm alto/bajo y de RMSSD cubren los extremos que el usuario configura. Las ventanas se solapan dentro de un registro, así que no son pacientes independientes. El escalador de lpm se ajustó al rango normal de MIT-BIH (aprox. 49–91 lpm); fuera de ese rango el valor se satura y manda el límite manual.

Un sensor BLE suele mandar un lpm suavizado una vez por segundo, no el lpm latido a latido del entrenamiento. Esa diferencia está dicha en `ml/reports/rhythm_metrics.json`.

## Cómo entrenar

```bash
python3 -m pip install -r ml/requirements.txt
python3 -m ml.ecg.train_ecg
python3 -m ml.rhythm.train_rhythm          # PhysioNet; si falla, usa series sintéticas y lo dice en el JSON
python3 -m pytest
```

`--source synthetic` fuerza el plan B del ritmo. Los JSON copian pesos, escalador y umbral a `mobile/assets/models/`.

## Cómo correr la app

```bash
cd mobile
flutter pub get
flutter analyze
flutter test
flutter run
```

Sin hardware: en Inicio, elige un modo del simulador y pulsa **Iniciar simulador**. Esos paquetes pasan por el mismo lector 0x2A37 que un sensor real.

Android de depuración: `flutter build apk --debug`. iOS no se compiló en este entorno; la configuración (permisos, `bluetooth-central`, HealthKit) está en el proyecto. Checklist de dispositivo real y de tiendas: [docs/pruebas.md](docs/pruebas.md) y [docs/publicacion.md](docs/publicacion.md).

## Notebooks

Los cuadernos originales están en `ml/notebooks/`. En ambos, la sensibilidad de la clase 5 usa `pred_5` (antes usaba `pred_3`).

- [Autoencoder_AnomaliasECG.ipynb](ml/notebooks/Autoencoder_AnomaliasECG.ipynb)
- [ECG_AA.ipynb](ml/notebooks/ECG_AA.ipynb)
