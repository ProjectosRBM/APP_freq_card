# Pruebas

## Lo que ya se ejecutó en este entorno

- `python3 -m pytest` (lector 0x2A37, HRV, ventanas RR/lpm, auditoría ECG5000, paridad TFLite).
- `flutter analyze` sin avisos.
- `flutter test` (los mismos vectores 0x2A37, HRV, reglas de alerta, y un recorrido de la interfaz: aviso → simulador → aparece un lpm).
- `flutter build apk --debug` generó `mobile/build/app/outputs/flutter-apk/app-debug.apk`. Ese APK no se sube al repositorio.

No hay iPhone ni banda en este entorno. iOS no se compiló.

## Con una banda o un reloj de verdad

1. Instala el APK de depuración o corre `flutter run` en un teléfono Android 8 o más nuevo (Android 12+ para el permiso de Bluetooth nuevo).
2. Acepta el aviso. Pulso no es un diagnóstico.
3. Enciende la banda en modo de frecuencia cardíaca estándar. Pulsa **Buscar sensor**. Debe salir en la lista (filtro `0x180D`).
4. Conecta. La notificación “Pulso está monitoreando” tiene que quedarse. El lpm de la app tiene que parecerse al de la banda, con el retraso normal de un aviso BLE.
5. Si la banda manda RR, en Inicio debe subir el RMSSD y el formato del paquete debe decir que llegaron intervalos.
6. Ponte y quítate la banda. Si el sensor informa contacto, debe decir “Sin contacto” y no tratar un lpm 0 como bradicardia.
7. Aléjate hasta perder la señal. A los ~8 s debe avisar “Se perdió la señal” y dejar de puntuar.
8. Baja el límite alto en Ajustes (por ejemplo 90) y camina. La alerta no debe salir al primer latido alto: espera unas lecturas seguidas. Al bajar el pulso, no debe apagarse en el primer valor: hay margen.
9. Manda la app al fondo unos minutos con la banda puesta. La notificación sigue y, al volver, el lpm sigue actualizándose. Si el sistema mata el proceso, anótalo: en Android 14+ el tipo `connectedDevice` exige una conexión real.
10. En Salud, pide el historial de 7 días. En Android 13 o menos, instala Health Connect antes. Confirma que son muestras viejas, no el latido de ahora.

## iOS, cuando haya un Mac y una cuenta de desarrollador

1. Abre `mobile/ios` en Xcode, firma el target Runner y activa HealthKit.
2. Revisa que el texto de Bluetooth y de Salud sale en español.
3. Con una banda BLE estándar, conecta, bloquea el teléfono y comprueba si el central sigue recibiendo con el modo `bluetooth-central`.
4. Fuerza el cierre desde el conmutador de apps: iOS corta el Bluetooth. Al abrir de nuevo, la restauración de estado puede recuperar el central; si no, hay que reconectar. Anótalo.
5. Apple Watch: no esperes verlo en el escaneo. Prueba solo la pantalla Salud.

## Simulador (sin hardware)

- Normal: lpm cerca de 70, sin alerta.
- Taquicardia: supera 120 lpm y, tras unas lecturas, alerta de límite alto.
- Bradicardia: por debajo de 45.
- Irregular: RMSSD alto.
- Sin señal: deja de mandar paquetes y avisa.

El modelo puede o no sumar un aviso. Las reglas de límite no dependen de él.
