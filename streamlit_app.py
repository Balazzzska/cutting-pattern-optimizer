import streamlit as st
import numpy as np
import plotly.graph_objects as go


# =============================================================================
# Streamlit web application for optimizing cut patterns
#
# This app takes a fixed total length T and a piece length A and explores
# different initial cut lengths to minimize waste.  It reproduces the core
# logic from a prototype written with matplotlib and mplcursors, but uses
# Plotly to render interactive charts in a browser.  The functions below are
# mostly direct translations of the original prototype, with minor tweaks to
# make them suitable for a web environment.
#
# Parameters:
#   A  -- length of each stock piece (cm)
#   T  -- total length for each row (cm)
#   LL -- minimum allowable length for any piece (cm)
#
# The app computes the waste percentage and number of rows for each possible
# initial cut length from 1 up to A.  It also provides a way to inspect
# individual cutting patterns and visualize them as coloured rectangles.
# =============================================================================


# Configure page
st.set_page_config(page_title="Cutting Pattern Optimizer", layout="wide")


# Default parameters.  You can make these interactive via Streamlit widgets
# later if desired.
A_DEFAULT = 129
T_DEFAULT = 456
LL_DEFAULT = 29


@st.cache_data
def compute_all(initial_A: int, total_T: int, min_LL: int):
    """
    Precompute the waste, total rows, and score for all possible initial pieces.

    The score is defined as waste / number_of_rows; lower is better.

    Returns
    -------
    x_values : list[int]
        Candidate initial piece lengths from 1 to A.
    waste_percent : list[float | None]
        Waste percentage for each candidate.  None if candidate is invalid.
    total_rows : list[float | None]
        Number of rows for each candidate.  None if candidate is invalid.
    scores : dict[int, float]
        Mapping from valid initial piece length to the waste/rows score.
    cache : dict[int, list[int]]
        Cache of generated rows to speed up repeated calls.
    """
    _cache: dict[int, list[int]] = {}

    def gen_row(initial_piece: int):
        # Generate one row starting with `initial_piece` and fill with pieces of
        # length A until the sum reaches T.
        if initial_piece in _cache:
            return _cache[initial_piece]
        row: list[int] = []
        row.append(initial_piece)
        # Keep adding full pieces of length A
        while np.sum(row) + initial_A < total_T:
            row.append(initial_A)
        last_piece = total_T - np.sum(row)
        # Discard rows where the last piece is too short
        if last_piece < min_LL:
            return None
        row.append(int(last_piece))
        _cache[initial_piece] = row
        return row

    def validate(initial_piece: int):
        # Determine if an initial piece yields a valid pattern and compute
        # discarded material.
        if initial_piece < min_LL:
            return False, 0, []
        rows: list[list[int]] = []
        row = gen_row(initial_piece)
        if row is None:
            return False, 0, []
        rows.append(row)
        while True:
            # For subsequent rows, the first piece is the remainder from the
            # previous row's last piece.
            whats_left = initial_A - rows[-1][-1]
            if whats_left < min_LL:
                # Last remainder too small – finished pattern
                discarded = initial_A - rows[-1][-1] + initial_A - initial_piece
                return True, discarded, rows
            row = gen_row(whats_left)
            if row is None:
                discarded = initial_A - rows[-1][-1] + initial_A - initial_piece
                return True, discarded, rows
            rows.append(row)

    x_values: list[int] = []
    waste_percent: list[float | None] = []
    total_rows: list[float | None] = []
    scores: dict[int, float] = {}

    for i in range(1, initial_A + 1):
        x_values.append(i)
        valid, discarded, rows = validate(i)
        num_rows = len(rows) * total_T  # total placed length across all rows
        if valid and num_rows > 0:
            waste = discarded / (discarded + num_rows) * 100
            waste_percent.append(waste)
            total_rows.append(num_rows / total_T)
            scores[i] = waste / (num_rows / total_T)
        else:
            waste_percent.append(None)
            total_rows.append(None)
    return x_values, waste_percent, total_rows, scores, _cache


def build_pattern_fig(rows: list[list[int]], total_T: int, initial_A: int, min_LL: int):
    """
    Build a Plotly figure that visualizes a cutting pattern.

    Parameters
    ----------
    rows : list of list of int
        A list of rows, where each row is a list of piece lengths.
    total_T : int
        The total length for each row (cm).
    initial_A : int
        The stock piece length (cm).
    min_LL : int
        Minimum allowable piece length (cm).

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Plotly figure showing the cutting pattern.
    """
    fig = go.Figure()
    d = len(rows)
    # Calculate total waste and placed lengths for title
    discarded_start = initial_A - rows[0][0]
    discarded_end = initial_A - rows[-1][-1]
    placed_sum = sum(sum(r) for r in rows)
    waste_total = discarded_start + discarded_end
    waste_pct = (waste_total / (waste_total + placed_sum)) * 100 if (waste_total + placed_sum) > 0 else 0

    # Draw 3 copies of the pattern (as per the prototype) to illustrate repetition
    for copy_idx in range(3):
        y_offset = -(copy_idx * d)
        # Discarded left piece
        fig.add_shape(
            type="rect",
            x0=0,
            y0=y_offset,
            x1= -discarded_start,
            y1=y_offset + 1,
            line=dict(color="black"),
            fillcolor="salmon"
        )
        fig.add_annotation(
            x=-(discarded_start / 2), y=y_offset + 0.5,
            text=str(discarded_start), showarrow=False
        )
        # Discarded right piece
        fig.add_shape(
            type="rect",
            x0=total_T,
            y0=y_offset + (d - 1),
            x1=total_T + discarded_end,
            y1=y_offset + d,
            line=dict(color="black"),
            fillcolor="salmon"
        )
        fig.add_annotation(
            x=total_T + discarded_end / 2,
            y=y_offset + d - 0.5,
            text=str(discarded_end),
            showarrow=False
        )
        # Draw pieces for each row
        for row_idx, row in enumerate(rows):
            left = 0
            for piece in row:
                fig.add_shape(
                    type="rect",
                    x0=left,
                    y0=y_offset - row_idx,
                    x1=left + piece,
                    y1=y_offset - row_idx + 1,
                    line=dict(color="black"),
                    fillcolor="lightblue"
                )
                fig.add_annotation(
                    x=left + piece / 2,
                    y=y_offset - row_idx + 0.5,
                    text=str(piece),
                    showarrow=False
                )
                left += piece

    fig.update_layout(
        title=(f"Cutting pattern for initial piece {rows[0][0]} cm | "
               f"Placed: {placed_sum/100:.2f} m, Discarded: {waste_total} cm, "
               f"Waste: {waste_pct:.2f}%"),
        xaxis_title="Length (cm)",
        yaxis=dict(visible=False),
        height=300 + 100 * len(rows),
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def main():
    st.title("Cutting Pattern Optimizer")
    st.write(
        """
        This tool explores different initial cut lengths for a given stock length (A),
        total row length (T) and minimum piece length (LL).  For each possible
        initial piece, it calculates the waste percentage and the number of rows
        required to fill the total length.  It also visualizes individual cutting
        patterns and highlights the most efficient patterns.
        """
    )

    # Sidebar parameters
    st.sidebar.header("Parameters")
    initial_A = st.sidebar.number_input("Piece length A (cm)", value=A_DEFAULT, min_value=10, max_value=1000)
    total_T = st.sidebar.number_input("Total length T (cm)", value=T_DEFAULT, min_value=50, max_value=5000)
    min_LL = st.sidebar.number_input("Minimum piece length LL (cm)", value=LL_DEFAULT, min_value=1, max_value=initial_A)

    # Compute all candidates
    x_values, waste_percent, total_rows, scores, cache = compute_all(initial_A, total_T, min_LL)

    # Display scatter plots
    col1, col2 = st.columns(2)
    with col1:
        waste_fig = go.Figure()
        waste_fig.add_trace(go.Scatter(x=x_values, y=waste_percent, mode='markers', name='Waste (%)'))
        waste_fig.update_layout(title="Waste percentage vs. initial piece length", xaxis_title="Initial piece (cm)", yaxis_title="Waste (%)")
        st.plotly_chart(waste_fig, use_container_width=True)
    with col2:
        rows_fig = go.Figure()
        rows_fig.add_trace(go.Scatter(x=x_values, y=total_rows, mode='markers', name='Rows'))
        rows_fig.update_layout(title="Total rows vs. initial piece length", xaxis_title="Initial piece (cm)", yaxis_title="Number of rows")
        st.plotly_chart(rows_fig, use_container_width=True)

    # Identify top N patterns
    valid_scores = sorted(scores.items(), key=lambda item: item[1])
    N = st.sidebar.slider("Number of top patterns to display", min_value=1, max_value=10, value=5)
    bestN = valid_scores[:N]
    st.sidebar.write("### Best patterns (lowest waste/rows)")
    for i, (init_piece, score) in enumerate(bestN, 1):
        st.sidebar.write(f"{i}. Initial piece: {init_piece} cm (score: {score:.4f})")

    # Choose a pattern to display
    choices = [init for init, _ in bestN]
    selected_init = st.selectbox("Select initial piece to view pattern", choices)

    # Build pattern figure
    # Retrieve rows for the selected initial piece from the cache
    # Create local functions that reuse the existing cache to avoid recomputation
    local_cache = cache

    def gen_row_local(initial_piece: int):
        if initial_piece in local_cache:
            return local_cache[initial_piece]
        row_local: list[int] = [initial_piece]
        while np.sum(row_local) + initial_A < total_T:
            row_local.append(initial_A)
        last_piece_local = total_T - np.sum(row_local)
        if last_piece_local < min_LL:
            return None
        row_local.append(int(last_piece_local))
        local_cache[initial_piece] = row_local
        return row_local

    def validate_local(initial_piece: int):
        if initial_piece < min_LL:
            return False, 0, []
        rows_local: list[list[int]] = []
        row_local = gen_row_local(initial_piece)
        if row_local is None:
            return False, 0, []
        rows_local.append(row_local)
        while True:
            whats_left_local = initial_A - rows_local[-1][-1]
            if whats_left_local < min_LL:
                discarded_local = initial_A - rows_local[-1][-1] + initial_A - initial_piece
                return True, discarded_local, rows_local
            row_local = gen_row_local(whats_left_local)
            if row_local is None:
                discarded_local = initial_A - rows_local[-1][-1] + initial_A - initial_piece
                return True, discarded_local, rows_local
            rows_local.append(row_local)

    valid, discarded, rows = validate_local(selected_init)
    if valid:
        pattern_fig = build_pattern_fig(rows, total_T, initial_A, min_LL)
        st.plotly_chart(pattern_fig, use_container_width=True)
    else:
        st.warning("Selected pattern is not valid.")


if __name__ == "__main__":
    main()
