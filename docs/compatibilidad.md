# Dispositivos

Pulso habla el perfil estándar de frecuencia cardíaca. No pide un acuerdo de partner.

## Sirve en vivo

Cualquier periférico que anuncie el servicio `0x180D` y notifique `0x2A37`:

- bandas de pecho que emiten pulso estándar (muchas Polar H9/H10, Garmin HRM, Wahoo, Coospo, Magene y equivalentes, en el modo de frecuencia cardíaca, no en un protocolo propietario);
- relojes o bandas con “difusión de frecuencia” / “HR broadcast” que usen ese mismo servicio.

Hay que confirmarlo con el escáner de la app: si el equipo no aparece filtrado por `0x180D`, Pulso no puede leerlo en vivo.

## No es tiempo real

- **Apple Watch.** No anuncia `0x180D` a apps de terceros. La vía es Salud (HealthKit): el reloj sincroniza y Pulso lee el historial, con retraso.
- **Relojes que solo sincronizan con su nube o con Health Connect** (parte de Wear OS, Pixel Watch, algunos Samsung si la lectura pasa por Health Connect). Sirve el historial, no el latido instantáneo, salvo que además emitan `0x180D`.

## No está integrado

SDK privados o con licencia de partner: Samsung Health SDK, Huawei Health, Garmin Health SDK, Polar SDK. Si en el futuro hiciera falta uno de esos, es una decisión de licencia y de contrato, no de esta versión.

## Simulador

Inicio → modo (normal, taquicardia, bradicardia, irregular, sin señal) → **Iniciar simulador**. Genera paquetes `0x2A37` y los pasa por el mismo lector. Sirve para desarrollar y para mostrar la app sin una banda.
