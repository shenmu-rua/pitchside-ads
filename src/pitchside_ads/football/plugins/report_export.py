"""按当前修订交付可独立核验的本机报告包。"""

from pitchside_ads.football.export import export_report
from pitchside_ads.football.registry import STAGES


@STAGES.register("report-export", description="核对帧与复核记录，导出报告、证据图及离线校验清单")
class ReportExport:
    __call__ = staticmethod(export_report)
