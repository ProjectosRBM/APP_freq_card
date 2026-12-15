import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:pulso/app.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('onboarding leads to a live simulator heart rate', (tester) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(const PulsoApp());
    await _until(tester, find.byKey(const Key('onboarding-next')));

    await tester.tap(find.byKey(const Key('onboarding-next')));
    await tester.pump();
    await tester.tap(find.byKey(const Key('onboarding-next')));
    await tester.pump();

    expect(find.textContaining('No es un dispositivo médico'), findsOneWidget);
    await tester.ensureVisible(find.byKey(const Key('disclaimer-checkbox')));
    await tester.tap(find.byKey(const Key('disclaimer-checkbox')));
    await tester.pump();
    await tester.ensureVisible(find.byKey(const Key('disclaimer-accept')));
    await tester.tap(find.byKey(const Key('disclaimer-accept')));
    await tester.pump();
    await _until(tester, find.text('Bienestar, no es un diagnóstico.'));
    await tester.scrollUntilVisible(find.byKey(const Key('start-simulator')), 200);

    await tester.tap(find.byKey(const Key('start-simulator')));
    await tester.pump();

    final bpm = tester.widget<Text>(find.byKey(const Key('bpm-value')));
    expect(bpm.data, isNot('--'));
    expect(int.parse(bpm.data!), inInclusiveRange(55, 95));
  });
}

Future<void> _until(WidgetTester tester, Finder finder) async {
  for (var i = 0; i < 40; i++) {
    if (finder.evaluate().isNotEmpty) return;
    await tester.pump(const Duration(milliseconds: 100));
  }
  final texts = tester
      .widgetList<Text>(find.byType(Text))
      .map((text) => text.data)
      .join(' | ');
  fail('No apareció $finder. Textos: $texts. Excepción: ${tester.takeException()}');
}
