def generate_latex_table():
    latex_table = r"""
    \begin{table}[h]
    \centering
    \begin{tabular}{|l|}
    \hline
    \textbf{Algorithm: Louvain-based Charging Station Location} \\ \hline
    \textbf{Input:} Nodes set $V$, number of stations $c$, minimum distance $\delta$, maximum distance to warehouse $\rho$, warehouse location $W$. \\
    \textbf{Output:} Set of charging station locations $L$. \\ \hline
    1. Initialize graph $G(V, E) \leftarrow \emptyset$ and set $L \leftarrow \emptyset$. \\
    2. \textbf{Construct Spatial Interaction Graph:} \\
    \quad \textbf{for} each node pair $(i, j) \in V \times V$ \textbf{do} \\
    \quad \quad Calculate Euclidean distance $d_{ij} = \text{dist}(\mathbf{p}_i, \mathbf{p}_j)$. \\
    \quad \quad Calculate time window urgency factor $f_{tw}$. \\
    \quad \quad Calculate edge weight $w_{ij}$. \\
    \quad \quad \textbf{if} $d_{ij} < 10 \cdot (f_{tw} + \frac{\min(td_i, td_j)}{10}) \cdot (1 + \frac{dw_i + dw_j}{20})$ \textbf{then} \\
    \quad \quad \quad $E \leftarrow E \cup \{(i, j, w_{ij})\}$. \\
    \quad \quad \textbf{end if} \\
    \quad \textbf{end for} \\ \hline
    3. \textbf{Detect Communities using Louvain Algorithm:} \\
    \quad $\text{communities} \leftarrow \text{Louvain}(G, \text{resolution}=1.2, \text{random_state}=42)$. \\
    \quad Initialize community set $C \leftarrow \emptyset$. \\ \hline
    4. \textbf{Calculate Community Centroids and Scores:} \\
    \quad \textbf{for} each community $c_k \in \text{communities}$ \textbf{do} \\
    \quad \quad Initialize weight sum $W_{\text{total}} \leftarrow 0$. \\
    \quad \quad Initialize weighted position sum $\mathbf{p}_{\text{sum}} \leftarrow (0, 0)$. \\
    \quad \quad \textbf{for} each node $i \in c_k$ \textbf{do} \\
    \quad \quad \quad Calculate node weight $w_i$. \\
    \quad \quad \quad $\mathbf{p}_{\text{sum}} \leftarrow \mathbf{p}_{\text{sum}} + w_i \cdot \mathbf{p}_i$. \\
    \quad \quad \quad $W_{\text{total}} \leftarrow W_{\text{total}} + w_i$. \\
    \quad \quad \textbf{end for} \\
    \quad \quad Calculate weighted centroid $\mathbf{p}_{c_k} = \mathbf{p}_{\text{sum}} / W_{\text{total}}$. \\
    \quad \quad Calculate community score $s_{c_k}$. \\
    \quad \quad $C \leftarrow C \cup \{(\mathbf{p}_{c_k}, s_{c_k})\}$. \\
    \quad \textbf{end for} \\ \hline
    5. \textbf{Select and Adjust Station Locations:} \\
    \quad Sort $C$ by $s_{c_k}$ in descending order. \\
    \quad \textbf{for} $k = 1$ to $\min(c, |C|)$ \textbf{do} \\
    \quad \quad $\mathbf{p}_{\text{station}} \leftarrow \mathbf{p}_{c_k}$. \\
    \quad \quad \textbf{if} $\text{dist}(\mathbf{p}_{\text{station}}, W) < 1.0$ \textbf{then} \\
    \quad \quad \quad Adjust position to ensure minimum distance from warehouse. \\
    \quad \quad \textbf{end if} \\
    \quad \quad \textbf{if} $\forall \mathbf{p} \in L, \text{dist}(\mathbf{p}_{\text{station}}, \mathbf{p}) \geq \delta$ \textbf{then} \\
    \quad \quad \quad $L \leftarrow L \cup \{\mathbf{p}_{\text{station}}\}$. \\
    \quad \quad \textbf{end if} \\
    \quad \textbf{end for} \\ \hline
    6. \textbf{Return} $L$. \\ \hline
    \end{tabular}
    \caption{Louvain-based Charging Station Location Algorithm}
    \end{table}
    """
    return latex_table

# Example usage
latex_code = generate_latex_table()
print(latex_code)