# Conjuntos de datos

El dueño puede distribuir la app comercialmente. Solo entran al entrenamiento publicado las bases con licencia abierta (aquí, Open Data Commons Attribution v1.0). Hay que citar la fuente. No se versionan las señales crudas: el script `python3 -m ml.rhythm.train_rhythm` las vuelve a bajar de PhysioNet.

Cita paraguas de PhysioNet: Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, Mietus JE, Moody GB, Peng CK, Stanley HE. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. Circulation. 2000;101(23):e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215

## Usados en el modelo de ritmo

Cada grabación es un sujeto. Ningún sujeto está en entrenamiento y en prueba a la vez. El umbral se fija solo con la validación de nsr2db (media + 2 desviaciones del error de reconstrucción). Las ventanas no se solapan dentro de una grabación.

| Conjunto | URL | Licencia | Sujetos | Señal | Uso |
| --- | --- | --- | --- | --- | --- |
| Normal Sinus Rhythm RR Interval Database (nsr2db) | https://physionet.org/content/nsr2db/1.0.0/ | ODC-By 1.0 | 54 (38 entrenamiento, 8 validación, 8 prueba interna) | Intervalos RR de ECG de larga duración | Entrenar el autoencoder solo con ventanas en ritmo sinusal, entre 50 y 100 lpm. Validar el umbral. Probar especificidad interna. |
| MIT-BIH Normal Sinus Rhythm (nsrdb) | https://physionet.org/content/nsrdb/1.0.0/ | ODC-By 1.0 | 18, todos fuera | Anotaciones de latidos, ECG de larga duración | Prueba externa de ritmo sinusal. No entra al entrenamiento. |
| MIT-BIH Atrial Fibrillation (afdb) | https://physionet.org/content/afdb/1.0.0/ | ODC-By 1.0 | 25, todos fuera | RR con anotación de ritmo (AFIB, flutter, sinusal) | Prueba externa de fibrilación y flutter. |
| Long Term AF (ltafdb) | https://physionet.org/content/ltafdb/1.0.0/ | ODC-By 1.0 | 84 grabaciones, todas fuera | RR y ritmo en registros largos | Segunda prueba externa de fibrilación, base completa apartada. |
| Congestive Heart Failure RR Interval (chf2db) | https://physionet.org/content/chf2db/1.0.0/ | ODC-By 1.0 | 29, todos fuera | Intervalos RR en insuficiencia cardíaca | Prueba externa. No es fibrilación: el ritmo puede parecer sinusal. |
| MIT-BIH Arrhythmia (mitdb) | https://physionet.org/content/mitdb/1.0.0/ | ODC-By 1.0 | 48 grabaciones, todas fuera | Anotaciones de latidos (ectopia, algunos tramos de FA) | Prueba externa de ectopia. Los registros 201 y 202 son la misma persona; los dos quedan en la prueba. |

Citas de cada base, además de la de PhysioNet:

- nsr2db: Stein PK et al. Normal Sinus Rhythm RR Interval Database. https://physionet.org/content/nsr2db/1.0.0/
- nsrdb: The MIT-BIH Normal Sinus Rhythm Database. https://physionet.org/content/nsrdb/1.0.0/
- afdb: Moody GB, Mark RG. A new method for detecting atrial fibrillation using R-R intervals. Computers in Cardiology, 1983. Base: https://physionet.org/content/afdb/1.0.0/
- ltafdb: Petrutiu S, Sahakian AV, Swiryn S. Long Term AF Database. https://physionet.org/content/ltafdb/1.0.0/
- chf2db: Baim DS et al. Congestive Heart Failure RR Interval Database. https://physionet.org/content/chf2db/1.0.0/
- mitdb: Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 2001. https://physionet.org/content/mitdb/1.0.0/

## Módulo de ECG (sin reentrenar)

| Conjunto | URL | Licencia | Uso |
| --- | --- | --- | --- |
| ECG5000 (archivo UCR; latidos de BIDMC chf07) | https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ y `ECG5000/` en este repo | La grabación de origen en PhysioNet (chfdb) es ODC-By. La página del archivo UCR no publica una licencia abierta de uso comercial. | Se deja el modelo que ya estaba. Hay que resolver esta licencia antes de una tienda comercial. No se usa para lpm. |

No se reentrenó el autoencoder de 140 puntos con otra base. PTB-XL es CC BY 4.0 y sí se podría usar, pero son ECG de 12 derivaciones y 10 segundos con etiquetas de diagnóstico: no es el mismo problema que un latido ya recortado a 140 muestras. El reto CinC 2017 es ODC-By y de una derivación, pero etiqueta el tramo entero (normal, FA, otro, ruido), no la forma de un latido de 140 puntos, y las ondas pesan mucho más que las anotaciones RR. Meterlo bien sería otro modelo, no un reemplazo del que ya corre en el teléfono.

## Revisados y no usados

| Conjunto | Licencia | Por qué no |
| --- | --- | --- |
| Icentia11k | CC BY-NC-SA 4.0 | No comercial. Queda fuera del entrenamiento y de la app. |
| PPG-DaLiA y otras bases de PPG de muñeca | No evaluadas como fuente de entrenamiento | La app no lee PPG. Lee lpm e intervalos RR del perfil Bluetooth. Hace falta un detector de pulso que esta versión no incluye. |
| BIDMC CHF (chfdb), ondas | ODC-By 1.0 | Es la grabación de la que sale ECG5000. No aporta intervalos RR nuevos respecto de chf2db, que sí se usa. |
