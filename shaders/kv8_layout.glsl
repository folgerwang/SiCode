// Two 256-component heads share a 528-byte block. Codes start at aligned 16-byte
// addresses and each head has four half-precision scales, one per 64 components.
uint kv8Codes(uint row) { return (row / 2u) * 132u + (row % 2u) * 64u; }
uint kv8Scales(uint row) { return (row / 2u) * 132u + 128u + (row % 2u) * 2u; }
