globalThis.a = "Global A";

const obj = {
  a: "Object A",
  b() { return this.a; }, 
  c: () => this.a,      
  d: this.a             
};

console.log(obj.b())
console.log(obj.c())
console.log(obj.d)