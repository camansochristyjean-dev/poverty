import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() => runApp(const IsleMobileApp());

class IsleMobileApp extends StatelessWidget {
  const IsleMobileApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ISLE Labor & Decent Work',
      theme: ThemeData(colorSchemeSeed: Colors.indigo, useMaterial3: true),
      home: const PredictorScreen(),
    );
  }
}

class PredictorScreen extends StatefulWidget {
  const PredictorScreen({super.key});

  @override
  State<PredictorScreen> createState() => _PredictorScreenState();
}

class _PredictorScreenState extends State<PredictorScreen> {
  final _ageCtrl = TextEditingController(text: '30');
  final _hoursCtrl = TextEditingController(text: '48');
  String _sex = 'Male';
  int _region = 1;
  Map<String, dynamic>? _results;
  bool _loading = false;

  Future<void> _predict() async {
    setState(() => _loading = true);
    try {
      final res = await http.post(
        Uri.parse('http://10.0.2.2:8000/api/v1/predict'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'age': int.tryParse(_ageCtrl.text) ?? 30,
          'sex': _sex,
          'city_municipality': _region,
          'industry': 'Manufacturing',
          'occupation': 'Machine Operator',
          'educational_attainment': 'High School',
          'employment_status': 'Regular',
          'hours_worked_per_week': int.tryParse(_hoursCtrl.text) ?? 48,
        }),
      );
      if (res.statusCode == 200) {
        setState(() => _results = jsonDecode(res.body)['predictions']);
      }
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('ISLE Poverty & Decent Work')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            TextField(controller: _ageCtrl, decoration: const InputDecoration(labelText: 'Age'), keyboardType: TextInputType.number),
            DropdownButtonFormField<String>(
              value: _sex,
              items: ['Male', 'Female'].map((e) => DropdownMenuItem(value: e, child: Text(e))).toList(),
              onChanged: (v) => setState(() => _sex = v!),
              decoration: const InputDecoration(labelText: 'Sex'),
            ),
            TextField(controller: _hoursCtrl, decoration: const InputDecoration(labelText: 'Hours Worked / Week'), keyboardType: TextInputType.number),
            const SizedBox(height: 16),
            ElevatedButton(
              onPressed: _loading ? null : _predict,
              child: Text(_loading ? 'Running Models...' : 'Evaluate Poverty & 4 Decent Work Pillars'),
            ),
            if (_results != null) ..._results!.entries.map((e) => Card(
              child: ListTile(
                title: Text(e.key.toUpperCase()),
                subtitle: Text('Probability: ${(e.value['probability'] * 100).toStringAsFixed(1)}%'),
                trailing: Chip(label: Text(e.value['prediction'] == 1 ? 'YES' : 'NO')),
              ),
            )),
          ],
        ),
      ),
    );
  }
}
