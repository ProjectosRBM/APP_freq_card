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

### Ritmo (licencia ODC-By; sujetos separados)

El modelo anterior solo veía MIT-BIH, con ventanas solapadas. El publicado ahora se entrena **solo** con ritmo sinusal de nsr2db (38 sujetos). El umbral sale de otros 8 sujetos de nsr2db. La prueba titular junta el sinusal apartado (8 de nsr2db + los 18 de nsrdb) contra fibrilación de afdb y ltafdb. Esas bases no entran al entrenamiento. Detalle y citas: [docs/datasets.md](docs/datasets.md).

| | Antes (solo MIT-BIH, ventanas solapadas) | Ahora (prueba externa de FA) |
| --- | --- | --- |
| RR, AUROC | 0.923 | 0.875 |
| RR, sensibilidad / especificidad (media+2σ) | 42.5 % / 99.6 % | 83.5 % / 75.1 % |
| lpm, AUROC | 0.982 | 0.963 |
| lpm, sensibilidad / especificidad (media+2σ) | 90.8 % / 93.7 % | 42.6 % / 97.7 % |

No es el mismo examen: antes la “anomalía” era ectopia dentro de MIT-BIH; ahora es fibrilación de otras bases. Con el modelo nuevo, en la prueba externa:

- Fibrilación, modelo RR: afdb sensibilidad 82 % (23 de 25 sujetos) y AUROC 0.87; ltafdb 84 % (70 de 77) y AUROC 0.88.
- Ectopia en MIT-BIH, modelo RR: sensibilidad 73 %, AUROC 0.81.
- Bradicardia (lpm medio &lt; 50): el modelo RR la marca (sensibilidad 100 % en los tramos que hay). La taquicardia regular casi no: el autoencoder reconstruye un RR rápido si es estable. Eso lo cubren los límites de lpm de la app, no el modelo.
- Insuficiencia cardíaca (chf2db), ritmo que parece sinusal: sensibilidad cerca del 6 % y AUROC por debajo de 0.5. El modelo **no** distingue ese patrón. Está dicho en el informe.

La especificidad del modelo RR en nsrdb (18 sujetos que nunca vio) es 73 %. La del modelo de lpm, en la misma base, es 98.5 %. Un sensor BLE suele mandar un lpm suavizado una vez por segundo; el entrenamiento usa el lpm latido a latido. Informe: `ml/reports/rhythm_metrics.json`. El modelo viejo quedó archivado en `ml/reports/rhythm_metrics_mitdb_only.json`.

## Cómo entrenar

```bash
python3 -m pip install -r ml/requirements.txt
python3 -m ml.ecg.train_ecg
python3 -m ml.rhythm.train_rhythm          # PhysioNet ODC-By; si falla, usa series sintéticas y lo dice en el JSON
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
