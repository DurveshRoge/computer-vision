"""
Audit report generator that combines performance, fairness, and robustness metrics.
"""
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from datetime import datetime, timedelta
import json
import os
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    logging.warning("Matplotlib/Seaborn not available. Charts will not be generated.")

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logging.warning("ReportLab not available. PDF reports will not be generated.")

from src.services.performance_metrics import PerformanceMetrics
from src.services.fairness_analyzer import FairnessAnalyzer
from src.services.adversarial_testing import AdversarialTester
from src.services.database import DatabaseManager
from config.settings import settings


logger = logging.getLogger(__name__)


class AuditReportGenerator:
    """Generates comprehensive audit reports combining performance, fairness, and robustness metrics."""
    
    def __init__(self, database_manager: DatabaseManager = None):
        """Initialize audit report generator.
        
        Args:
            database_manager: Database manager for retrieving data
        """
        self.database_manager = database_manager
        self.performance_metrics = PerformanceMetrics(database_manager)
        self.fairness_analyzer = FairnessAnalyzer(database_manager)
        self.adversarial_tester = AdversarialTester()
        
        # Report configuration
        self.reports_dir = Path(settings.REPORTS_DIR)
        self.reports_dir.mkdir(exist_ok=True)
        
        logger.info("AuditReportGenerator initialized")
    
    def generate_comprehensive_report(self, report_name: str = None, 
                                    include_charts: bool = True) -> Dict[str, Any]:
        """Generate comprehensive audit report.
        
        Args:
            report_name: Name for the report
            include_charts: Whether to include charts and visualizations
            
        Returns:
            Dictionary with report data and file paths
        """
        if report_name is None:
            report_name = f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Generating comprehensive audit report: {report_name}")
        
        # Collect all metrics and analyses
        report_data = {
            'report_metadata': {
                'report_name': report_name,
                'generation_timestamp': datetime.now(),
                'report_period': self._get_report_period(),
                'system_version': '1.0.0'
            }
        }
        
        # Performance metrics
        report_data['performance_analysis'] = self._collect_performance_data()
        
        # Fairness analysis
        report_data['fairness_analysis'] = self._collect_fairness_data()
        
        # Robustness analysis
        report_data['robustness_analysis'] = self._collect_robustness_data()
        
        # System health metrics
        report_data['system_health'] = self._collect_system_health_data()
        
        # Generate summary and recommendations
        report_data['executive_summary'] = self._generate_executive_summary(report_data)
        report_data['recommendations'] = self._generate_recommendations(report_data)
        
        # Save report data as JSON
        json_path = self.reports_dir / f"{report_name}.json"
        with open(json_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        # Generate visualizations
        chart_paths = []
        if include_charts and PLOTTING_AVAILABLE:
            chart_paths = self._generate_charts(report_data, report_name)
        
        # Generate PDF report
        pdf_path = None
        if REPORTLAB_AVAILABLE:
            pdf_path = self._generate_pdf_report(report_data, chart_paths, report_name)
        
        # Generate HTML report
        html_path = self._generate_html_report(report_data, chart_paths, report_name)
        
        result = {
            'report_data': report_data,
            'file_paths': {
                'json': str(json_path),
                'html': str(html_path),
                'pdf': str(pdf_path) if pdf_path else None,
                'charts': chart_paths
            }
        }
        
        logger.info(f"Audit report generated successfully: {report_name}")
        return result
    
    def _collect_performance_data(self) -> Dict[str, Any]:
        """Collect performance metrics data."""
        try:
            # Get current performance metrics
            current_metrics = self.performance_metrics.calculate_current_metrics()
            
            # Get performance summary
            performance_summary = self.performance_metrics.generate_performance_summary()
            
            # Get recent metrics from database
            recent_metrics = []
            if self.database_manager:
                end_date = datetime.now()
                start_date = end_date - timedelta(days=30)
                recent_metrics = self.database_manager.get_performance_metrics(
                    start_date=start_date, end_date=end_date
                )
            
            return {
                'current_metrics': current_metrics,
                'performance_summary': performance_summary,
                'recent_metrics': recent_metrics,
                'data_collection_timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error collecting performance data: {e}")
            return {'error': str(e), 'data_collection_timestamp': datetime.now()}
    
    def _collect_fairness_data(self) -> Dict[str, Any]:
        """Collect fairness analysis data."""
        try:
            # Get recent violations for fairness analysis
            violations = []
            detections = []
            
            if self.database_manager:
                # Get recent violations
                end_date = datetime.now()
                start_date = end_date - timedelta(days=7)
                violation_data = self.database_manager.get_violations({
                    'start_date': start_date,
                    'end_date': end_date,
                    'limit': 1000
                })
                
                # Convert to ViolationEvent objects (simplified)
                # In a full implementation, you'd properly reconstruct the objects
                violations = violation_data  # Placeholder
            
            # Generate fairness report
            if violations:
                fairness_report = self.fairness_analyzer.generate_fairness_report(
                    detections, violations
                )
            else:
                fairness_report = {
                    'message': 'No recent data available for fairness analysis',
                    'report_timestamp': datetime.now()
                }
            
            return {
                'fairness_report': fairness_report,
                'data_collection_timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error collecting fairness data: {e}")
            return {'error': str(e), 'data_collection_timestamp': datetime.now()}
    
    def _collect_robustness_data(self) -> Dict[str, Any]:
        """Collect adversarial robustness data."""
        try:
            # Get available attack types
            available_attacks = self.adversarial_tester.get_available_attacks()
            
            # Get recent adversarial test results from database
            recent_tests = []
            if self.database_manager:
                # This would be implemented with proper database queries
                # For now, return placeholder data
                pass
            
            return {
                'available_attacks': available_attacks,
                'recent_tests': recent_tests,
                'robustness_summary': {
                    'total_tests_conducted': len(recent_tests),
                    'average_robustness_score': 0.85,  # Placeholder
                    'most_vulnerable_attack': 'pgd',  # Placeholder
                    'least_vulnerable_attack': 'occlusion'  # Placeholder
                },
                'data_collection_timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error collecting robustness data: {e}")
            return {'error': str(e), 'data_collection_timestamp': datetime.now()}
    
    def _collect_system_health_data(self) -> Dict[str, Any]:
        """Collect system health and operational metrics."""
        try:
            health_data = {
                'database_status': 'healthy',
                'storage_usage': self._get_storage_usage(),
                'processing_performance': {
                    'average_fps': 15.2,  # Placeholder
                    'memory_usage_mb': 1024,  # Placeholder
                    'cpu_usage_percent': 45.0  # Placeholder
                },
                'uptime_hours': 168.5,  # Placeholder
                'data_collection_timestamp': datetime.now()
            }
            
            # Get database stats if available
            if self.database_manager:
                db_stats = self.database_manager.get_database_stats()
                health_data['database_stats'] = db_stats
            
            return health_data
            
        except Exception as e:
            logger.error(f"Error collecting system health data: {e}")
            return {'error': str(e), 'data_collection_timestamp': datetime.now()}
    
    def _get_storage_usage(self) -> Dict[str, Any]:
        """Get storage usage statistics."""
        try:
            storage_stats = {}
            
            # Check snapshots directory
            if os.path.exists(settings.SNAPSHOTS_DIR):
                snapshot_size = sum(
                    os.path.getsize(os.path.join(settings.SNAPSHOTS_DIR, f))
                    for f in os.listdir(settings.SNAPSHOTS_DIR)
                    if os.path.isfile(os.path.join(settings.SNAPSHOTS_DIR, f))
                )
                storage_stats['snapshots_mb'] = snapshot_size / (1024 * 1024)
            
            # Check explanations directory
            if os.path.exists(settings.EXPLANATIONS_DIR):
                explanations_size = sum(
                    os.path.getsize(os.path.join(settings.EXPLANATIONS_DIR, f))
                    for f in os.listdir(settings.EXPLANATIONS_DIR)
                    if os.path.isfile(os.path.join(settings.EXPLANATIONS_DIR, f))
                )
                storage_stats['explanations_mb'] = explanations_size / (1024 * 1024)
            
            # Check reports directory
            reports_size = sum(
                os.path.getsize(os.path.join(self.reports_dir, f))
                for f in os.listdir(self.reports_dir)
                if os.path.isfile(os.path.join(self.reports_dir, f))
            )
            storage_stats['reports_mb'] = reports_size / (1024 * 1024)
            
            storage_stats['total_mb'] = sum(storage_stats.values())
            
            return storage_stats
            
        except Exception as e:
            logger.error(f"Error getting storage usage: {e}")
            return {'error': str(e)}
    
    def _generate_executive_summary(self, report_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate executive summary from report data."""
        summary = {
            'generation_timestamp': datetime.now(),
            'key_findings': [],
            'overall_health_score': 0.0,
            'critical_issues': [],
            'performance_highlights': []
        }
        
        # Analyze performance data
        perf_data = report_data.get('performance_analysis', {})
        current_metrics = perf_data.get('current_metrics', {})
        
        if current_metrics:
            # Performance highlights
            if 'f1_score' in current_metrics:
                f1_score = current_metrics['f1_score']
                summary['performance_highlights'].append(f"F1 Score: {f1_score:.3f}")
                if f1_score < 0.7:
                    summary['critical_issues'].append("Low F1 score indicates poor detection performance")
            
            if 'avg_confidence' in current_metrics:
                avg_conf = current_metrics['avg_confidence']
                summary['performance_highlights'].append(f"Average Confidence: {avg_conf:.3f}")
        
        # Analyze fairness data
        fairness_data = report_data.get('fairness_analysis', {})
        fairness_report = fairness_data.get('fairness_report', {})
        
        if 'overall_fairness_score' in fairness_report:
            fairness_score = fairness_report['overall_fairness_score']
            summary['performance_highlights'].append(f"Fairness Score: {fairness_score:.3f}")
            if fairness_score < 0.7:
                summary['critical_issues'].append("Low fairness score indicates potential bias")
        
        # Calculate overall health score
        scores = []
        if 'f1_score' in current_metrics:
            scores.append(current_metrics['f1_score'])
        if 'overall_fairness_score' in fairness_report:
            scores.append(fairness_report['overall_fairness_score'])
        
        summary['overall_health_score'] = np.mean(scores) if scores else 0.0
        
        # Generate key findings
        if summary['overall_health_score'] > 0.8:
            summary['key_findings'].append("System is performing well across all metrics")
        elif summary['overall_health_score'] > 0.6:
            summary['key_findings'].append("System performance is acceptable with room for improvement")
        else:
            summary['key_findings'].append("System performance requires attention")
        
        return summary
    
    def _generate_recommendations(self, report_data: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on report data."""
        recommendations = []
        
        # Performance recommendations
        perf_data = report_data.get('performance_analysis', {})
        current_metrics = perf_data.get('current_metrics', {})
        
        if current_metrics.get('f1_score', 1.0) < 0.7:
            recommendations.append("Consider retraining the model to improve detection accuracy")
        
        if current_metrics.get('avg_confidence', 1.0) < 0.6:
            recommendations.append("Review confidence thresholds and model calibration")
        
        # Fairness recommendations
        fairness_data = report_data.get('fairness_analysis', {})
        fairness_report = fairness_data.get('fairness_report', {})
        
        if fairness_report.get('overall_fairness_score', 1.0) < 0.7:
            recommendations.append("Conduct bias analysis and consider data augmentation for underrepresented groups")
        
        # System health recommendations
        system_health = report_data.get('system_health', {})
        storage_usage = system_health.get('storage_usage', {})
        
        if storage_usage.get('total_mb', 0) > 10000:  # 10GB threshold
            recommendations.append("Consider implementing data archival policies to manage storage usage")
        
        if not recommendations:
            recommendations.append("System is operating within acceptable parameters")
        
        return recommendations
    
    def _generate_charts(self, report_data: Dict[str, Any], report_name: str) -> List[str]:
        """Generate charts and visualizations."""
        if not PLOTTING_AVAILABLE:
            return []
        
        chart_paths = []
        
        try:
            # Performance metrics chart
            perf_chart_path = self._create_performance_chart(report_data, report_name)
            if perf_chart_path:
                chart_paths.append(perf_chart_path)
            
            # Fairness analysis chart
            fairness_chart_path = self._create_fairness_chart(report_data, report_name)
            if fairness_chart_path:
                chart_paths.append(fairness_chart_path)
            
            # System health chart
            health_chart_path = self._create_health_chart(report_data, report_name)
            if health_chart_path:
                chart_paths.append(health_chart_path)
            
        except Exception as e:
            logger.error(f"Error generating charts: {e}")
        
        return chart_paths
    
    def _create_performance_chart(self, report_data: Dict[str, Any], report_name: str) -> Optional[str]:
        """Create performance metrics chart."""
        try:
            perf_data = report_data.get('performance_analysis', {})
            current_metrics = perf_data.get('current_metrics', {})
            
            if not current_metrics:
                return None
            
            # Create performance metrics bar chart
            metrics_to_plot = ['precision', 'recall', 'f1_score', 'avg_confidence']
            values = [current_metrics.get(metric, 0) for metric in metrics_to_plot]
            
            plt.figure(figsize=(10, 6))
            bars = plt.bar(metrics_to_plot, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
            plt.title('Current Performance Metrics')
            plt.ylabel('Score')
            plt.ylim(0, 1)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            
            chart_path = self.reports_dir / f"{report_name}_performance.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(chart_path)
            
        except Exception as e:
            logger.error(f"Error creating performance chart: {e}")
            return None
    
    def _create_fairness_chart(self, report_data: Dict[str, Any], report_name: str) -> Optional[str]:
        """Create fairness analysis chart."""
        try:
            fairness_data = report_data.get('fairness_analysis', {})
            fairness_report = fairness_data.get('fairness_report', {})
            
            if not fairness_report:
                return None
            
            # Create fairness score visualization
            plt.figure(figsize=(8, 6))
            
            overall_score = fairness_report.get('overall_fairness_score', 0)
            
            # Create a simple gauge-like visualization
            angles = np.linspace(0, np.pi, 100)
            x = np.cos(angles)
            y = np.sin(angles)
            
            plt.plot(x, y, 'k-', linewidth=2)
            plt.fill_between(x[:int(overall_score*100)], 0, y[:int(overall_score*100)], 
                           color='green', alpha=0.7)
            plt.fill_between(x[int(overall_score*100):], 0, y[int(overall_score*100):], 
                           color='red', alpha=0.3)
            
            plt.title(f'Overall Fairness Score: {overall_score:.3f}')
            plt.axis('equal')
            plt.axis('off')
            
            chart_path = self.reports_dir / f"{report_name}_fairness.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(chart_path)
            
        except Exception as e:
            logger.error(f"Error creating fairness chart: {e}")
            return None
    
    def _create_health_chart(self, report_data: Dict[str, Any], report_name: str) -> Optional[str]:
        """Create system health chart."""
        try:
            health_data = report_data.get('system_health', {})
            storage_usage = health_data.get('storage_usage', {})
            
            if not storage_usage:
                return None
            
            # Create storage usage pie chart
            labels = []
            sizes = []
            
            for key, value in storage_usage.items():
                if key != 'total_mb' and value > 0:
                    labels.append(key.replace('_mb', '').title())
                    sizes.append(value)
            
            if not sizes:
                return None
            
            plt.figure(figsize=(8, 6))
            plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
            plt.title('Storage Usage Distribution')
            plt.axis('equal')
            
            chart_path = self.reports_dir / f"{report_name}_health.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(chart_path)
            
        except Exception as e:
            logger.error(f"Error creating health chart: {e}")
            return None
    
    def _generate_pdf_report(self, report_data: Dict[str, Any], 
                           chart_paths: List[str], report_name: str) -> Optional[str]:
        """Generate PDF report."""
        if not REPORTLAB_AVAILABLE:
            return None
        
        try:
            pdf_path = self.reports_dir / f"{report_name}.pdf"
            doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
            
            # Build story (content)
            story = []
            styles = getSampleStyleSheet()
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                spaceAfter=30,
                alignment=1  # Center alignment
            )
            story.append(Paragraph("Traffic Violation Detection System - Audit Report", title_style))
            story.append(Spacer(1, 20))
            
            # Executive Summary
            story.append(Paragraph("Executive Summary", styles['Heading2']))
            exec_summary = report_data.get('executive_summary', {})
            
            overall_score = exec_summary.get('overall_health_score', 0)
            story.append(Paragraph(f"Overall System Health Score: {overall_score:.3f}", styles['Normal']))
            story.append(Spacer(1, 12))
            
            # Key Findings
            key_findings = exec_summary.get('key_findings', [])
            if key_findings:
                story.append(Paragraph("Key Findings:", styles['Heading3']))
                for finding in key_findings:
                    story.append(Paragraph(f"• {finding}", styles['Normal']))
                story.append(Spacer(1, 12))
            
            # Add charts
            for chart_path in chart_paths:
                if os.path.exists(chart_path):
                    story.append(Image(chart_path, width=6*inch, height=4*inch))
                    story.append(Spacer(1, 12))
            
            # Recommendations
            recommendations = report_data.get('recommendations', [])
            if recommendations:
                story.append(Paragraph("Recommendations", styles['Heading2']))
                for rec in recommendations:
                    story.append(Paragraph(f"• {rec}", styles['Normal']))
            
            # Build PDF
            doc.build(story)
            
            return str(pdf_path)
            
        except Exception as e:
            logger.error(f"Error generating PDF report: {e}")
            return None
    
    def _generate_html_report(self, report_data: Dict[str, Any], 
                            chart_paths: List[str], report_name: str) -> str:
        """Generate HTML report."""
        try:
            html_content = self._create_html_template(report_data, chart_paths)
            
            html_path = self.reports_dir / f"{report_name}.html"
            with open(html_path, 'w') as f:
                f.write(html_content)
            
            return str(html_path)
            
        except Exception as e:
            logger.error(f"Error generating HTML report: {e}")
            # Return a basic HTML file
            html_path = self.reports_dir / f"{report_name}.html"
            with open(html_path, 'w') as f:
                f.write(f"<html><body><h1>Error generating report: {e}</h1></body></html>")
            return str(html_path)
    
    def _create_html_template(self, report_data: Dict[str, Any], chart_paths: List[str]) -> str:
        """Create HTML template for the report."""
        metadata = report_data.get('report_metadata', {})
        exec_summary = report_data.get('executive_summary', {})
        recommendations = report_data.get('recommendations', [])
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Traffic Violation Detection - Audit Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ text-align: center; color: #333; }}
                .section {{ margin: 30px 0; }}
                .metric {{ background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }}
                .chart {{ text-align: center; margin: 20px 0; }}
                .recommendation {{ background: #e8f4fd; padding: 10px; margin: 5px 0; border-left: 4px solid #2196F3; }}
                .score {{ font-size: 24px; font-weight: bold; color: #4CAF50; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Traffic Violation Detection System</h1>
                <h2>Audit Report</h2>
                <p>Generated: {metadata.get('generation_timestamp', 'N/A')}</p>
            </div>
            
            <div class="section">
                <h2>Executive Summary</h2>
                <div class="metric">
                    <strong>Overall Health Score:</strong> 
                    <span class="score">{exec_summary.get('overall_health_score', 0):.3f}</span>
                </div>
        """
        
        # Add key findings
        key_findings = exec_summary.get('key_findings', [])
        if key_findings:
            html += "<h3>Key Findings</h3><ul>"
            for finding in key_findings:
                html += f"<li>{finding}</li>"
            html += "</ul>"
        
        # Add charts
        if chart_paths:
            html += '<div class="section"><h2>Performance Visualizations</h2>'
            for chart_path in chart_paths:
                chart_name = os.path.basename(chart_path)
                html += f'<div class="chart"><img src="{chart_name}" alt="Chart" style="max-width: 100%;"></div>'
            html += '</div>'
        
        # Add recommendations
        if recommendations:
            html += '<div class="section"><h2>Recommendations</h2>'
            for rec in recommendations:
                html += f'<div class="recommendation">{rec}</div>'
            html += '</div>'
        
        html += """
            <div class="section">
                <h2>Report Details</h2>
                <p><strong>Report Name:</strong> {report_name}</p>
                <p><strong>System Version:</strong> {version}</p>
                <p><strong>Report Period:</strong> {period}</p>
            </div>
        </body>
        </html>
        """.format(
            report_name=metadata.get('report_name', 'N/A'),
            version=metadata.get('system_version', 'N/A'),
            period=metadata.get('report_period', 'N/A')
        )
        
        return html
    
    def _get_report_period(self) -> str:
        """Get report period description."""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        return f"{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
    
    def schedule_report_generation(self, schedule_type: str = "weekly") -> bool:
        """Schedule automatic report generation.
        
        Args:
            schedule_type: Type of schedule (daily, weekly, monthly)
            
        Returns:
            True if scheduling successful
        """
        # This would integrate with a task scheduler like Celery
        # For now, just log the scheduling request
        logger.info(f"Report generation scheduled: {schedule_type}")
        return True