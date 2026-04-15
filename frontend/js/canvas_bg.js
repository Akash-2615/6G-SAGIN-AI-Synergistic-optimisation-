class SaginNetworkBg {
  constructor() {
    this.canvas = document.getElementById('saginCanvas');
    if (!this.canvas) return;
    this.ctx = this.canvas.getContext('2d');
    
    this.nodes = [];
    this.numNodes = 90; // Adjusts density of the floating network
    this.maxDistance = 160; // Max distance for FSO logic drawing
    this.mouse = { x: null, y: null, radius: 200 };
    
    this.resize();
    this.initNodes();
    
    window.addEventListener('resize', () => this.resize());
    
    // Optional interactive hover beam logic
    window.addEventListener('mousemove', (e) => {
      this.mouse.x = e.x;
      this.mouse.y = e.y;
    });
    window.addEventListener('mouseout', () => {
      this.mouse.x = null;
      this.mouse.y = null;
    });
    
    this.animate();
  }

  resize() {
    this.canvas.width = window.innerWidth;
    this.canvas.height = window.innerHeight;
  }

  initNodes() {
    this.nodes = [];
    for (let i = 0; i < this.numNodes; i++) {
      this.nodes.push({
        x: Math.random() * this.canvas.width,
        y: Math.random() * this.canvas.height,
        // Orbital drift velocities
        vx: (Math.random() - 0.5) * 0.6,
        vy: (Math.random() - 0.5) * 0.6,
        size: Math.random() * 1.5 + 1.5,
        // 10% chance to act as a brightly glowing LEO satellite router
        isSat: Math.random() > 0.9 
      });
    }
  }

  animate() {
    // Soft clear for trailing effects
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    
    // Update vector positions
    for (const node of this.nodes) {
      node.x += node.vx;
      node.y += node.vy;
      
      // Screen wrapping
      if (node.x < 0) node.x = this.canvas.width;
      if (node.x > this.canvas.width) node.x = 0;
      if (node.y < 0) node.y = this.canvas.height;
      if (node.y > this.canvas.height) node.y = 0;
    }
    
    // Draw mathematical FSO laser links between proximity nodes
    for (let i = 0; i < this.nodes.length; i++) {
      for (let j = i + 1; j < this.nodes.length; j++) {
        const dx = this.nodes[i].x - this.nodes[j].x;
        const dy = this.nodes[i].y - this.nodes[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        
        if (dist < this.maxDistance) {
          // Opacity mathematically tied to proximity
          const alpha = 1 - (dist / this.maxDistance);
          this.ctx.beginPath();
          
          // Draw standard faint neural mesh links
          this.ctx.strokeStyle = `rgba(30, 80, 150, ${alpha * 0.35})`;
          
          // If a satellite is connecting, draw a distinct highly-visible blue laser beam
          if (this.nodes[i].isSat || this.nodes[j].isSat) {
              this.ctx.strokeStyle = `rgba(0, 212, 255, ${alpha * 0.6})`;
          }
          
          this.ctx.lineWidth = alpha * 1.5;
          this.ctx.moveTo(this.nodes[i].x, this.nodes[i].y);
          this.ctx.lineTo(this.nodes[j].x, this.nodes[j].y);
          this.ctx.stroke();
        }
      }
      
      // Mouse interaction -> draws blue mesh toward the cursor acting as an interactive Ground Station Request!
      if (this.mouse.x != null) {
          const dxMouse = this.nodes[i].x - this.mouse.x;
          const dyMouse = this.nodes[i].y - this.mouse.y;
          const distMouse = Math.sqrt(dxMouse*dxMouse + dyMouse*dyMouse);
          if (distMouse < this.mouse.radius) {
              const alphaMouse = 1 - (distMouse / this.mouse.radius);
              this.ctx.beginPath();
              this.ctx.strokeStyle = `rgba(0, 255, 157, ${alphaMouse * 0.4})`; // Green interactive beam
              this.ctx.lineWidth = alphaMouse * 1.8;
              this.ctx.moveTo(this.nodes[i].x, this.nodes[i].y);
              this.ctx.lineTo(this.mouse.x, this.mouse.y);
              this.ctx.stroke();
          }
      }
    }
    
    // Draw the actual node anchor points last so they render above lines
    for (const node of this.nodes) {
      this.ctx.beginPath();
      this.ctx.arc(node.x, node.y, node.isSat ? Math.abs(Math.sin(Date.now()*0.002))*1.5 + node.size*1.5 : node.size, 0, Math.PI * 2);
      
      this.ctx.fillStyle = node.isSat ? '#00d4ff' : '#475569';
      
      // Radiating glow for LEO Satellites
      if (node.isSat) {
          this.ctx.shadowBlur = 15;
          this.ctx.shadowColor = '#00d4ff';
      } else {
          this.ctx.shadowBlur = 0;
      }
      this.ctx.fill();
    }
    
    requestAnimationFrame(() => this.animate());
  }
}

// Bind globally over execution
window.addEventListener('load', () => {
  new SaginNetworkBg();
});
