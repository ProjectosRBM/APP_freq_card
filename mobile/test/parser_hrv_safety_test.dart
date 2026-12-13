import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:pulso/domain/ecg_import.dart';
import 'package:pulso/domain/heart_rate_parser.dart';
import 'package:pulso/domain/hrv.dart';
import 'package:pulso/domain/safety_monitor.dart';

void main() {
  test('0x2A37 vectors match the shared spec fixture', () {
    final file = File('test/fixtures/hr_2a37_vectors.json');
    final payload = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;
    final cases = payload['cases'] as List;
    expect(cases, isNotEmpty);
    for (final raw in cases) {
      final testCase = raw as Map<String, dynamic>;
      final bytes = (testCase['bytes'] as List).map((value) => (value as num).toInt()).toList();
      final outcome = parseHeartRateMeasurement(bytes, receivedAt: DateTime.utc(2026));
      expect(outcome.ok, testCase['ok'], reason: testCase['name'] as String);
      if (testCase['ok'] != true) {
        expect(outcome.error, testCase['error'], reason: testCase['name'] as String);
        continue;
      }
      final measurement = outcome.measurement!;
      expect(measurement.bpm, testCase['bpm'], reason: testCase['name'] as String);
      expect(measurement.hrFormat, testCase['hr_format']);
      expect(measurement.sensorContact.name, _contactName(testCase['sensor_contact'] as String));
      expect(measurement.energyExpendedKj, testCase['energy_expended_kj']);
      final expectedRr = (testCase['rr_seconds'] as List).map((value) => (value as num).toDouble());
      expect(measurement.rrSeconds, expectedRr);
    }
  });

  test('encoder roundtrip preserves heart rate and RR', () {
    final bytes = encodeHeartRate(
      bpm: 70,
      rrSeconds: const [1.0, 0.5],
      sensorContact: SensorContact.detected,
    );
    final outcome = parseHeartRateMeasurement(bytes);
    expect(outcome.ok, isTrue);
    expect(outcome.measurement!.bpm, 70);
    expect(outcome.measurement!.rrSeconds, [1.0, 0.5]);
    expect(outcome.measurement!.sensorContact, SensorContact.detected);
  });

  test('HRV matches the hand calculation used by the Python pipeline', () {
    const rr = [0.8, 1.0];
    expect(sampleStd(rr), closeTo(sqrt(0.02), 1e-12));
    expect(rmssdSeconds(rr), closeTo(0.2, 1e-12));
    expect(pnn50(rr), 100);
    expect(meanBpm(rr), closeTo(67.5, 1e-12));
    expect(hrvSnapshot(rr).rmssdMs, closeTo(200, 1e-9));
    expect(sampleStd(const [0.8]), isNull);
  });

  test('high heart rate alerts only after consecutive confirmations', () {
    final monitor = SafetyMonitor();
    final config = const SafetyConfig(cooldown: Duration(seconds: 30));
    final start = DateTime(2026, 1, 1, 12);
    SafetyDecision? fired;
    for (var i = 0; i < 2; i++) {
      final out = monitor.evaluate(
        now: start.add(Duration(seconds: i)),
        lastPacketAt: start.add(Duration(seconds: i)),
        config: config,
        bpm: 140,
      );
      expect(out, isEmpty);
    }
    final third = monitor.evaluate(
      now: start.add(const Duration(seconds: 2)),
      lastPacketAt: start.add(const Duration(seconds: 2)),
      config: config,
      bpm: 140,
    );
    expect(third, hasLength(1));
    fired = third.single;
    expect(fired.kind, AlertKind.highBpm);
    final repeat = monitor.evaluate(
      now: start.add(const Duration(seconds: 3)),
      lastPacketAt: start.add(const Duration(seconds: 3)),
      config: config,
      bpm: 150,
    );
    expect(repeat, isEmpty);
    expect(monitor.isActive(AlertKind.highBpm), isTrue);
  });

  test('bpm of zero does not count as bradycardia', () {
    final monitor = SafetyMonitor();
    const config = SafetyConfig();
    final now = DateTime(2026, 1, 1, 12);
    for (var i = 0; i < 5; i++) {
      final out = monitor.evaluate(
        now: now.add(Duration(seconds: i)),
        lastPacketAt: now.add(Duration(seconds: i)),
        config: config,
        bpm: 0,
      );
      expect(out.where((item) => item.kind == AlertKind.lowBpm), isEmpty);
    }
  });

  test('signal loss suppresses rate alerts', () {
    final monitor = SafetyMonitor();
    const config = SafetyConfig(signalLoss: Duration(seconds: 8));
    final now = DateTime(2026, 1, 1, 12, 0, 20);
    final out = monitor.evaluate(
      now: now,
      lastPacketAt: now.subtract(const Duration(seconds: 9)),
      config: config,
      bpm: 150,
    );
    expect(out.single.kind, AlertKind.signalLost);
    expect(monitor.isActive(AlertKind.highBpm), isFalse);
  });

  test('resample keeps endpoints and length', () {
    final ramp = List<double>.generate(10, (i) => i.toDouble());
    final resampled = resampleLinear(ramp, 140);
    expect(resampled, hasLength(140));
    expect(resampled.first, 0);
    expect(resampled.last, 9);
  });

  test('labeled ECG rows drop the class column', () {
    final table = parseNumericTable('1,0.1,0.2\n2,0.3,0.4\n');
    expect(beatsFromTable(table!), isNull);
    final beats = NumericTable([
      [1, ...List<double>.filled(140, 0.2)],
    ]);
    final parsed = beatsFromTable(beats);
    expect(parsed, isNotNull);
    expect(parsed!.single, hasLength(140));
  });
}

String _contactName(String wire) {
  switch (wire) {
    case 'not_supported':
      return 'notSupported';
    case 'not_detected':
      return 'notDetected';
    case 'detected':
      return 'detected';
    default:
      return wire;
  }
}
