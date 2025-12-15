import React, { useState } from 'react';
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { motion } from "framer-motion";

function dot(a, b) {
  return a.map((row, i) => b[0].map((_, j) => row.reduce((sum, val, k) => sum + val * b[k][j], 0)));
}

function transpose(m) {
  return m[0].map((_, i) => m.map(row => row[i]));
}

function softmax(x) {
  return x.map(row => {
    const max = Math.max(...row);
    const exps = row.map(v => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b);
    return exps.map(v => v / sum);
  });
}

function normalize(x) {
  return x.map(row => {
    const mean = row.reduce((a, b) => a + b, 0) / row.length;
    const std = Math.sqrt(row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length);
    return row.map(v => (v - mean) / (std + 1e-6));
  });
}

export default function TransformerVisualizer() {
  const [input, setInput] = useState("[[1,0],[0,1],[1,1]]");
  const [result, setResult] = useState(null);

  function computeTransformer() {
    const X = JSON.parse(input);
    const Wq = [[0.1, 0.2], [0.3, 0.4]];
    const Wk = [[0.2, 0.1], [0.4, 0.3]];
    const Wv = [[0.5, 0.6], [0.7, 0.8]];

    const Q = dot(X, Wq);
    const K = dot(X, Wk);
    const V = dot(X, Wv);

    const KT = transpose(K);
    const scores = dot(Q, KT).map(row => row.map(v => v / Math.sqrt(K[0].length)));
    const attn = softmax(scores);
    const Z = dot(attn, V);
    const normZ = normalize(Z);

    setResult({ Q, K, V, scores, attn, Z, normZ });
  }

  return (
    <div className="p-6 space-y-6">
      <h1 className="text-2xl font-bold">Transformer Step Visualizer</h1>
      <div className="flex gap-4">
        <Input value={input} onChange={e => setInput(e.target.value)} className="w-full" />
        <Button onClick={computeTransformer}>Compute</Button>
      </div>
      {result && (
        <motion.div layout className="grid grid-cols-2 gap-4">
          {Object.entries(result).map(([key, matrix]) => (
            <Card key={key}>
              <CardContent className="p-4">
                <h2 className="font-semibold text-lg mb-2">{key}</h2>
                <pre className="text-sm whitespace-pre-wrap">{JSON.stringify(matrix, null, 2)}</pre>
              </CardContent>
            </Card>
          ))}
        </motion.div>
      )}
    </div>
  );
}
