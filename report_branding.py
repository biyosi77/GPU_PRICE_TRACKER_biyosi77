"""Publication credit shared by the tracker reports."""

REPORT_CREDIT = "by biyosi research"


def add_chart_credit(figure, *, footer_y: float) -> None:
    """Add a footer credit and a muted credit inside each visible chart panel."""
    figure.text(
        0.97,
        footer_y,
        REPORT_CREDIT,
        color="#CBD5E1",
        fontsize=10,
        fontweight="bold",
        ha="right",
    )
    for axis in figure.axes:
        if axis.get_visible():
            axis.text(
                0.97,
                0.08,
                REPORT_CREDIT,
                transform=axis.transAxes,
                color="#CBD5E1",
                alpha=0.24,
                fontsize=11,
                ha="right",
                va="bottom",
                clip_on=True,
                zorder=2.6,
            )
