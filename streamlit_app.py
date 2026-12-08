import 'package:flutter/material.dart';

void main() {
  runApp(const PovertyAnalyticsApp());
}

class PovertyAnalyticsApp extends StatelessWidget {
  const PovertyAnalyticsApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Poverty & Decent Work Analytics',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        scaffoldBackgroundColor: const Color(0xFFFFF6F2),
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFFE06D53),
          primary: const Color(0xFFE06D53),
          secondary: const Color(0xFFFF9E80),
        ),
        useMaterial3: true,
      ),
      home: const DashboardScreen(),
    );
  }
}

class DashboardScreen extends StatefulWidget {
  const DashboardScreen({super.key});

  @override
  State<DashboardScreen> createState() => _DashboardScreenState();
}

class _DashboardScreenState extends State<DashboardScreen> {
  int _selectedIndex = 0;

  @override
  Widget build(BuildContext context) {
    final pages = [
      _buildDescriptiveTab(),
      _buildPredictiveTab(),
      _buildDecentWorkTab(),
    ];

    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFFE06D53),
        foregroundColor: Colors.white,
        title: const Row(
          children: [
            Icon(Icons.home_work_rounded, color: Colors.white),
            SizedBox(width: 10),
            Expanded(
              child: Text(
                'Poverty & Decent Work Analytics',
                style: TextStyle(fontWeight: FontWeight.bold, fontSize: 17),
              ),
            ),
          ],
        ),
      ),
      body: pages[_selectedIndex],
      bottomNavigationBar: NavigationBar(
        backgroundColor: const Color(0xFFFFEAE2),
        indicatorColor: const Color(0xFFFFB085),
        selectedIndex: _selectedIndex,
        onDestinationSelected: (idx) => setState(() => _selectedIndex = idx),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.bar_chart), label: 'Descriptive'),
          NavigationDestination(icon: Icon(Icons.analytics), label: 'Predictive & ROC'),
          NavigationDestination(icon: Icon(Icons.work_outline), label: 'Decent Work'),
        ],
      ),
    );
  }

  Widget _kpiCard(String title, String value, String subtitle) {
    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(14),
        border: const Border(left: BorderSide(color: Color(0xFFE06D53), width: 5)),
        boxShadow: [
          BoxShadow(color: Colors.deepOrange.withOpacity(0.08), blurRadius: 8, offset: const Offset(0, 3)),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: Color(0xFF8C584C))),
          const SizedBox(height: 4),
          Text(value, style: const TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Color(0xFFB84A32))),
          Text(subtitle, style: const TextStyle(fontSize: 12, color: Color(0xFFA66E60))),
        ],
      ),
    );
  }

  Widget _buildDescriptiveTab() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        _kpiCard('National Poor Families (2021)', '4,739.8K', '+17.34% change vs 2018'),
        _kpiCard('National Poverty Threshold (2021)', '₱14,498', '+14.72% change vs 2018'),
        _kpiCard('Scatter Filter (>= 85K Families)', 'High-Burden Regions', 'Threshold vs Poor Families 2021'),
      ],
    );
  }

  Widget _buildPredictiveTab() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        _kpiCard('Gaussian Naive Bayes (Poverty)', '92.59% Accuracy', 'Precision: 92.31% | Recall: 92.31% | F1: 92.31%'),
        _kpiCard('Decision Tree (Poverty)', '92.59% Accuracy', 'Precision: 86.67% | Recall: 100.00% | F1: 92.86%'),
        _kpiCard('ROC Curve & AUC Comparison', 'GNB & DT Evaluated', 'Positive Class: High_Poverty_2021'),
      ],
    );
  }

  Widget _buildDecentWorkTab() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        _kpiCard('Confusion Matrices (4 Models)', 'GNB, DT, LR, RF', 'Target: High_Unemployment (Median Split)'),
        _kpiCard('Logistic Regression & Random Forest', 'Included & Benchmarked', 'Accuracy, Precision, Recall, F1 & Feature Importance'),
      ],
    );
  }
}
