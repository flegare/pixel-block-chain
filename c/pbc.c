/*
 * pbc.c — Pixel Block Chain, single-file C reference port (grid mode, k=1)
 *
 * Bit-identical with the Python reference implementation (golden-tested):
 *   protect: PROTECT an RGB image (per-tile hash-linked chains in the LSBs)
 *   verify:  per-tile GREEN / YELLOW / RED / ABSENT verdicts
 *
 * Zero dependencies beyond libc + the bundled stb_image headers (PNG I/O).
 * Build:   cc -O2 pbc.c -o pbc
 * Usage:   ./pbc protect in.png out.png [originator] [timestamp]
 *          ./pbc verify  in.png
 *
 * MIT License - Copyright (c) 2026 François Légaré
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fenv.h>
#include <time.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

/* ============================== SHA-256 ================================= */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } sha256_t;
static const uint32_t K256[64] = {
 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROTR(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void sha256_init(sha256_t*s){
  static const uint32_t H0[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                               0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  memcpy(s->h,H0,sizeof H0); s->len=0; s->n=0;
}
static void sha256_block(sha256_t*s,const uint8_t*p){
  uint32_t w[64],a,b,c,d,e,f,g,h,t1,t2; int i;
  for(i=0;i<16;i++) w[i]=(uint32_t)p[4*i]<<24|(uint32_t)p[4*i+1]<<16|(uint32_t)p[4*i+2]<<8|p[4*i+3];
  for(i=16;i<64;i++){
    uint32_t s0=ROTR(w[i-15],7)^ROTR(w[i-15],18)^(w[i-15]>>3);
    uint32_t s1=ROTR(w[i-2],17)^ROTR(w[i-2],19)^(w[i-2]>>10);
    w[i]=w[i-16]+s0+w[i-7]+s1;
  }
  a=s->h[0];b=s->h[1];c=s->h[2];d=s->h[3];e=s->h[4];f=s->h[5];g=s->h[6];h=s->h[7];
  for(i=0;i<64;i++){
    uint32_t S1=ROTR(e,6)^ROTR(e,11)^ROTR(e,25);
    uint32_t ch=(e&f)^((~e)&g);
    t1=h+S1+ch+K256[i]+w[i];
    uint32_t S0=ROTR(a,2)^ROTR(a,13)^ROTR(a,22);
    uint32_t mj=(a&b)^(a&c)^(b&c);
    t2=S0+mj;
    h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
  }
  s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;
}
static void sha256_update(sha256_t*s,const void*data,size_t len){
  const uint8_t*p=data; s->len+=len;
  while(len){
    size_t take=64-s->n; if(take>len)take=len;
    memcpy(s->buf+s->n,p,take); s->n+=take; p+=take; len-=take;
    if(s->n==64){ sha256_block(s,s->buf); s->n=0; }
  }
}
static void sha256_final(sha256_t*s,uint8_t out[32]){
  uint64_t bits=s->len*8; int i;
  uint8_t pad=0x80; sha256_update(s,&pad,1);
  uint8_t z=0; while(s->n!=56) sha256_update(s,&z,1);
  uint8_t lb[8]; for(i=0;i<8;i++) lb[i]=(uint8_t)(bits>>(56-8*i));
  sha256_update(s,lb,8);
  for(i=0;i<8;i++){ out[4*i]=(uint8_t)(s->h[i]>>24); out[4*i+1]=(uint8_t)(s->h[i]>>16);
                    out[4*i+2]=(uint8_t)(s->h[i]>>8); out[4*i+3]=(uint8_t)s->h[i]; }
}
static void sha256(const void*data,size_t len,uint8_t out[32]){
  sha256_t s; sha256_init(&s); sha256_update(&s,data,len); sha256_final(&s,out);
}

/* ============================ PBC protocol ============================== */
static const uint8_t SYNC[6]={0xA5,0xC3,0x96,0xA5,0xC3,0x96};
#define PBC_VERSION 0x01
#define BLOCK_BYTES 32
#define BLOCK_BITS  256
#define PIXELS_PER_BLOCK 86         /* k=1: 3 bits/pixel */
#define SYNC_HAMMING_THRESHOLD 6
#define DEFAULT_TILE 128
#define OP_CAMERA_ISP 0x0001

static uint16_t crc16_ccitt(const uint8_t*d,size_t n){
  uint32_t crc=0xFFFF;
  for(size_t i=0;i<n;i++){ crc^=(uint32_t)d[i]<<8;
    for(int b=0;b<8;b++) crc=(crc&0x8000)?((crc<<1)^0x1021)&0xFFFF:(crc<<1)&0xFFFF; }
  return (uint16_t)crc;
}
static uint32_t originator_id(const char*identity){
  uint8_t h[32]; sha256(identity,strlen(identity),h);
  return (uint32_t)h[0]<<24|(uint32_t)h[1]<<16|(uint32_t)h[2]<<8|h[3];
}
static void genesis_hash(uint32_t oid,uint8_t tx,uint8_t ty,uint32_t ts,uint8_t out6[6]){
  uint8_t d[10],h[32];                       /* struct.pack('>IBBI') */
  d[0]=(uint8_t)(oid>>24);d[1]=(uint8_t)(oid>>16);d[2]=(uint8_t)(oid>>8);d[3]=(uint8_t)oid;
  d[4]=tx; d[5]=ty; uint32_t t=ts&0xFFFFFF;
  d[6]=(uint8_t)(t>>24);d[7]=(uint8_t)(t>>16);d[8]=(uint8_t)(t>>8);d[9]=(uint8_t)t;
  sha256(d,10,h); memcpy(out6,h,6);
}
static void chain_hash(const uint8_t prev[32],uint8_t out6[6]){
  uint8_t h[32]; sha256(prev,32,h); memcpy(out6,h,6);
}
/* Python round() = banker's rounding = IEEE nearbyint under default mode */
static void compute_grid(int W,int H,int target,int*cols,int*rows,int*tw,int*th){
  int c=(int)nearbyint((double)W/target); if(c<1)c=1; if(c>255)c=255;
  int r=(int)nearbyint((double)H/target); if(r<1)r=1; if(r>255)r=255;
  *cols=c; *rows=r; *tw=W/c; *th=H/r;
}
static void serialize_block(uint8_t out[32],uint32_t oid,uint16_t opcode,
                            uint16_t idx,uint8_t tx,uint8_t ty,uint32_t ts_delta,
                            uint32_t ext,const uint8_t chain[6]){
  memcpy(out,SYNC,6);
  out[6]=PBC_VERSION;
  out[7]=(uint8_t)(oid>>24);out[8]=(uint8_t)(oid>>16);out[9]=(uint8_t)(oid>>8);out[10]=(uint8_t)oid;
  out[11]=(uint8_t)(opcode>>8);out[12]=(uint8_t)opcode;
  out[13]=(uint8_t)(idx>>8);out[14]=(uint8_t)idx;
  out[15]=tx; out[16]=ty;
  out[17]=(uint8_t)(ts_delta>>16);out[18]=(uint8_t)(ts_delta>>8);out[19]=(uint8_t)ts_delta;
  out[20]=(uint8_t)(ext>>24);out[21]=(uint8_t)(ext>>16);out[22]=(uint8_t)(ext>>8);out[23]=(uint8_t)ext;
  uint16_t crc=crc16_ccitt(out,24);
  out[24]=(uint8_t)(crc>>8);out[25]=(uint8_t)crc;
  memcpy(out+26,chain,6);
}

/* Embed 256 bits (MSB-first) into LSBs, 1 bit per channel R,G,B per pixel.
 * tile: pointer to interleaved RGB rows of the tile REGION inside the full
 * image; we walk the tile's own row-major order via (tw,stride).           */
static void embed_block(uint8_t*img,int stride,int x0,int tw,
                        int start_px,const uint8_t block[32]){
  int bit=0;
  for(int p=start_px; bit<BLOCK_BITS; p++){
    int py=p/tw, px=p%tw;
    uint8_t*pix=img+(size_t)py*stride+(size_t)(x0+px)*3;
    for(int ch=0; ch<3 && bit<BLOCK_BITS; ch++,bit++){
      int v=(block[bit>>3]>>(7-(bit&7)))&1;
      pix[ch]=(uint8_t)((pix[ch]&0xFE)|v);
    }
  }
}
static void extract_block(const uint8_t*img,int stride,int x0,int tw,
                          int start_px,uint8_t out[32]){
  memset(out,0,32); int bit=0;
  for(int p=start_px; bit<BLOCK_BITS; p++){
    int py=p/tw, px=p%tw;
    const uint8_t*pix=img+(size_t)py*stride+(size_t)(x0+px)*3;
    for(int ch=0; ch<3 && bit<BLOCK_BITS; ch++,bit++)
      out[bit>>3]|=(uint8_t)((pix[ch]&1)<<(7-(bit&7)));
  }
}

/* ============================== protect ================================= */
static void protect(uint8_t*img,int W,int H,const char*orig,uint32_t timestamp){
  uint32_t oid=originator_id(orig);
  uint32_t ts_delta=timestamp&0xFFFFFF;         /* timestamp % 2^24 */
  int cols,rows,tw,th; compute_grid(W,H,DEFAULT_TILE,&cols,&rows,&tw,&th);
  int stride=W*3;
  for(int ty=0;ty<rows;ty++) for(int tx=0;tx<cols;tx++){
    int x0=tx*tw, x1=(tx<cols-1)?(tx+1)*tw:W;
    int y0=ty*th, y1=(ty<rows-1)?(ty+1)*th:H;
    int rw=x1-x0, rh=y1-y0;
    long total=(long)rw*rh;
    if(total<PIXELS_PER_BLOCK) continue;
    long nblocks=total/PIXELS_PER_BLOCK;
    uint8_t gen[6]; genesis_hash(oid,(uint8_t)tx,(uint8_t)ty,timestamp,gen);
    uint8_t prev[32], blk[32], ch6[6];
    uint8_t*tile=img+(size_t)y0*stride;         /* row base; x offset via x0 */
    for(long i=0;i<nblocks;i++){
      if(i==0) memcpy(ch6,gen,6); else chain_hash(prev,ch6);
      serialize_block(blk,oid,OP_CAMERA_ISP,(uint16_t)(i&0xFFFF),
                      (uint8_t)tx,(uint8_t)ty,ts_delta,0,ch6);
      memcpy(prev,blk,32);
      embed_block(tile,stride,x0,rw,(int)(i*PIXELS_PER_BLOCK),blk);
    }
  }
}

/* ============================== verify ================================== */
enum {S_GREEN=0,S_YELLOW=1,S_RED=2,S_ABSENT=3};
static int sync_ok(const uint8_t*b){
  int d=0; for(int i=0;i<6;i++) d+=__builtin_popcount(b[i]^SYNC[i]);
  return d<=SYNC_HAMMING_THRESHOLD;
}
static int verify(const uint8_t*img,int W,int H,int*counts){
  int cols,rows,tw,th; compute_grid(W,H,DEFAULT_TILE,&cols,&rows,&tw,&th);
  int stride=W*3;
  long total_blocks=0;
  counts[0]=counts[1]=counts[2]=counts[3]=0;
  for(int ty=0;ty<rows;ty++) for(int tx=0;tx<cols;tx++){
    int x0=tx*tw, x1=(tx<cols-1)?(tx+1)*tw:W;
    int y0=ty*th, y1=(ty<rows-1)?(ty+1)*th:H;
    int rw=x1-x0, rh=y1-y0;
    long total=(long)rw*rh;
    if(total<PIXELS_PER_BLOCK){ counts[S_ABSENT]++; continue; }
    long nblocks=total/PIXELS_PER_BLOCK;
    total_blocks+=nblocks;
    const uint8_t*tile=img+(size_t)y0*stride;
    int has_red=0,has_yellow=0,has_green=0,has_absent=0;
    uint8_t prev[32]; int have_prev=0;
    for(long i=0;i<nblocks;i++){
      uint8_t b[32];
      extract_block(tile,stride,x0,rw,(int)(i*PIXELS_PER_BLOCK),b);
      if(!sync_ok(b)){ has_absent=1; have_prev=0; continue; }
      uint16_t crc=(uint16_t)(b[24]<<8|b[25]);
      if(crc!=crc16_ccitt(b,24)){ has_red=1; memcpy(prev,b,32); have_prev=1; continue; }
      if(i==0){
        uint32_t boid=(uint32_t)b[7]<<24|(uint32_t)b[8]<<16|(uint32_t)b[9]<<8|b[10];
        uint32_t bts=(uint32_t)b[17]<<16|(uint32_t)b[18]<<8|b[19];
        uint8_t g[6]; genesis_hash(boid,(uint8_t)tx,(uint8_t)ty,bts,g);
        if(memcmp(b+26,g,6)!=0){ has_yellow=1; memcpy(prev,b,32); have_prev=1; continue; }
      } else {
        if(!have_prev){ has_yellow=1; memcpy(prev,b,32); have_prev=1; continue; }
        uint8_t e[6]; chain_hash(prev,e);
        if(memcmp(b+26,e,6)!=0){ has_yellow=1; memcpy(prev,b,32); have_prev=1; continue; }
      }
      has_green=1; memcpy(prev,b,32); have_prev=1;
    }
    int st = has_red?S_RED : has_yellow?S_YELLOW :
             (has_absent&&!has_green)?S_ABSENT : S_GREEN;
    counts[st]++;
  }
  int tiles=cols*rows;
  printf("PBC Verification Report (C port)\n");
  printf("==================================================\n");
  printf("Image: %dx%d (%ld pixels)\n",W,H,(long)W*H);
  printf("Grid:  %dx%d tiles  (%d total)\n",cols,rows,tiles);
  printf("Blocks: %ld\n\n",total_blocks);
  printf("  GREEN  (intact):     %5d (%.1f%%)\n",counts[0],100.0*counts[0]/tiles);
  printf("  YELLOW (re-encoded): %5d (%.1f%%)\n",counts[1],100.0*counts[1]/tiles);
  printf("  RED    (tampered):   %5d (%.1f%%)\n",counts[2],100.0*counts[2]/tiles);
  printf("  ABSENT (no PBC):     %5d (%.1f%%)\n\n",counts[3],100.0*counts[3]/tiles);
  printf("Integrity score: %.1f%%\n",100.0*counts[0]/tiles);
  return counts[2]?2:counts[1]?1:counts[3]==tiles?3:0;
}

/* ================================ main ================================== */
int main(int argc,char**argv){
  if(argc<3){
    fprintf(stderr,"usage: %s protect in.png out.png [originator] [timestamp]\n"
                   "       %s verify  in.png\n",argv[0],argv[0]);
    return 2;
  }
  int W,H,n;
  uint8_t*img=stbi_load(argv[2],&W,&H,&n,3);
  if(!img){ fprintf(stderr,"cannot read %s\n",argv[2]); return 1; }

  if(!strcmp(argv[1],"protect")){
    if(argc<4){ fprintf(stderr,"protect needs out.png\n"); return 2; }
    const char*orig = argc>4?argv[4]:"pbc-reference-encoder";
    uint32_t ts = argc>5?(uint32_t)strtoul(argv[5],NULL,10):(uint32_t)time(NULL);
    clock_t t0=clock();
    protect(img,W,H,orig,ts);
    double ms=1000.0*(clock()-t0)/CLOCKS_PER_SEC;
    if(!stbi_write_png(argv[3],W,H,3,img,W*3)){ fprintf(stderr,"write failed\n"); return 1; }
    printf("protected %dx%d in %.1f ms (encode only, excl. PNG I/O)\n",W,H,ms);
  } else if(!strcmp(argv[1],"verify")){
    int counts[4];
    clock_t t0=clock();
    int rc=verify(img,W,H,counts);
    double ms=1000.0*(clock()-t0)/CLOCKS_PER_SEC;
    printf("verified in %.1f ms\n",ms);
    stbi_image_free(img);
    return rc==0||rc==3?0:rc;
  } else {
    fprintf(stderr,"unknown command %s\n",argv[1]); return 2;
  }
  stbi_image_free(img);
  return 0;
}
