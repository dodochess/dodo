// Annihilator — UCI chess engine written from scratch.
// Bitboards + magic attacks, PVS alpha-beta, TT, null move, LMR, LMP, futility, SEE, killers/history.
#include <bits/stdc++.h>
#include <immintrin.h>
#include <thread>
#include <atomic>
using namespace std;
typedef uint64_t U64;
#define BIT(s) (1ULL << (s))
enum { WHITE, BLACK };
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
const int NOPIECE = 12, MAXPLY = 128;
const int INF = 32000, MATE = 31000, MATE_BOUND = 30000;

static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int popcnt(U64 b) { return __builtin_popcountll(b); }
static inline int poplsb(U64 &b) { int s = lsb(b); b &= b - 1; return s; }

// ---------------- attacks ----------------
U64 knightAtt[64], kingAtt[64], pawnAtt[2][64];
struct Magic { U64 mask, magic; U64 *att; int shift; };
Magic rookM[64], bishopM[64];
U64 rookTab[102400], bishopTab[5248];
U64 rngState = 0x9E3779B97F4A7C15ULL;
U64 rnd() { rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27; return rngState * 2685821657736338717ULL; }
static const int DIRS[2][4][2] = {{{1,1},{1,-1},{-1,1},{-1,-1}}, {{1,0},{-1,0},{0,1},{0,-1}}};

U64 slide(int sq, U64 occ, int rook) {
    U64 a = 0;
    for (int i = 0; i < 4; i++) {
        int dr = DIRS[rook][i][0], df = DIRS[rook][i][1], r = sq / 8 + dr, f = sq % 8 + df;
        while (r >= 0 && r < 8 && f >= 0 && f < 8) { int s = r * 8 + f; a |= BIT(s); if (occ & BIT(s)) break; r += dr; f += df; }
    }
    return a;
}
U64 slideMask(int sq, int rook) {
    U64 a = 0;
    for (int i = 0; i < 4; i++) {
        int dr = DIRS[rook][i][0], df = DIRS[rook][i][1], r = sq / 8 + dr, f = sq % 8 + df;
        while (r + dr >= 0 && r + dr < 8 && f + df >= 0 && f + df < 8) { a |= BIT(r * 8 + f); r += dr; f += df; }
    }
    return a;
}
void initSlider(int rook) {
    U64 *tab = rook ? rookTab : bishopTab;
    static U64 occs[4096], atts[4096];
    for (int sq = 0; sq < 64; sq++) {
        Magic &m = (rook ? rookM : bishopM)[sq];
        m.mask = slideMask(sq, rook);
        int bits = popcnt(m.mask), k = 0;
        m.shift = 64 - bits; m.att = tab;
        U64 o = 0;
        do { occs[k] = o; atts[k] = slide(sq, o, rook); k++; o = (o - m.mask) & m.mask; } while (o);
        vector<int> epoch(1 << bits, 0); int cnt = 0;
        for (;;) {
            U64 mg = rnd() & rnd() & rnd();
            if (popcnt((m.mask * mg) >> 56) < 6) continue;
            cnt++; bool ok = true;
            for (int i = 0; i < k && ok; i++) {
                int idx = (int)((occs[i] * mg) >> m.shift);
                if (epoch[idx] < cnt) { epoch[idx] = cnt; tab[idx] = atts[i]; }
                else if (tab[idx] != atts[i]) ok = false;
            }
            if (ok) { m.magic = mg; break; }
        }
        tab += (1 << bits);
    }
}
static inline U64 bAtt(int s, U64 o) { Magic &m = bishopM[s]; return m.att[((o & m.mask) * m.magic) >> m.shift]; }
static inline U64 rAtt(int s, U64 o) { Magic &m = rookM[s]; return m.att[((o & m.mask) * m.magic) >> m.shift]; }
static inline U64 attacksOf(int pt, int s, U64 o) {
    switch (pt) {
        case KNIGHT: return knightAtt[s];
        case BISHOP: return bAtt(s, o);
        case ROOK: return rAtt(s, o);
        case QUEEN: return bAtt(s, o) | rAtt(s, o);
        default: return kingAtt[s];
    }
}
void initAttacks() {
    for (int s = 0; s < 64; s++) {
        int r = s / 8, f = s % 8;
        const int kn[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
        for (auto &d : kn) { int rr = r + d[0], ff = f + d[1]; if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) knightAtt[s] |= BIT(rr * 8 + ff); }
        for (int dr = -1; dr <= 1; dr++) for (int df = -1; df <= 1; df++) {
            if (!dr && !df) continue; int rr = r + dr, ff = f + df;
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) kingAtt[s] |= BIT(rr * 8 + ff);
        }
        if (r < 7) { if (f > 0) pawnAtt[WHITE][s] |= BIT(s + 7); if (f < 7) pawnAtt[WHITE][s] |= BIT(s + 9); }
        if (r > 0) { if (f > 0) pawnAtt[BLACK][s] |= BIT(s - 9); if (f < 7) pawnAtt[BLACK][s] |= BIT(s - 7); }
    }
    initSlider(0); initSlider(1);
}

// ---------------- position ----------------
U64 zPiece[12][64], zSide, zCastle[16], zEp[8];
int castleMask[64];
// ---------------- NNUE (Dodo's own network) ----------------
// (768 -> 256) x 2 perspectives -> SCReLU -> 8 output buckets (chosen by piece count).
// Feature = piece * 64 + square, seen from each side.
#ifndef NN_HIDDEN
#define NN_HIDDEN 256 // build with -DNN_HIDDEN=512 for the bigger network
#endif
#ifndef NN_KB
#define NN_KB 1 // king buckets: 1 = plain 768 inputs; 4 = inputs depend on where the own king stands (+ board mirroring)
#endif
const int NN_IN = 768 * NN_KB, NN_H = NN_HIDDEN, NN_OB = 8, NN_QA = 255, NN_QB = 64, NN_SCALE = 400;
struct Net { int16_t fw[NN_IN * NN_H]; int16_t fb[NN_H]; int16_t ow[NN_OB][2 * NN_H]; int32_t ob[NN_OB]; };
static inline int nnBucket(U64 occ) { return min(NN_OB - 1, (popcnt(occ) - 2) / 4); }
Net *net = nullptr; // nullptr -> hand-written evaluation
// king key of one perspective: bucket * 2 + mirrored. Own king on files e-h -> the board is mirrored for that side.
static inline int nnKingKey(int persp, int ksq) {
    if (NN_KB == 1) return 0;
    int s = persp ? ksq ^ 56 : ksq, f = s & 7, r = s >> 3, mir = f >= 4;
    if (mir) f = 7 - f;
    int b = r == 0 ? (f < 2 ? 0 : 1) : (r == 1 ? 2 : 3); // back rank corner / back rank centre / 2nd rank / advanced
    return b * 2 + mir;
}
static inline int nnFeatK(int persp, int pc, int sq, int kkey) {
    int s = persp ? sq ^ 56 : sq; if (kkey & 1) s ^= 7;
    int p = persp ? (pc + 6) % 12 : pc;
    return (kkey >> 1) * 768 + p * 64 + s;
}
static inline int nnFeat(int persp, int pc, int s) { return nnFeatK(persp, pc, s, 0); }
bool loadNet(const void *data, size_t size) {
    if (size != sizeof(Net)) return false;
    alignas(64) static Net buf;
    memcpy(&buf, data, sizeof(Net)); net = &buf; return true;
}
bool loadNetFile(const string &path) {
    FILE *f = fopen(path.c_str(), "rb"); if (!f) return false;
    vector<char> d(sizeof(Net) + 1); size_t n = fread(d.data(), 1, d.size(), f); fclose(f);
    return loadNet(d.data(), n);
}

// Pieces put or removed by the last move (at most 4: castling). The search turns this into an
// accumulator update on its own per-ply stack, so the position itself stays small to copy.
struct DirtyList { int8_t n; int8_t pc[4], sq[4], sign[4]; };
struct Pos {
    U64 bb[12], occ[3]; int8_t board[64]; int side, ep, castle, half; U64 key, pkey;
    DirtyList dl;
    void put(int pc, int s) {
        bb[pc] |= BIT(s); occ[pc / 6] |= BIT(s); occ[2] |= BIT(s); board[s] = pc; key ^= zPiece[pc][s]; if (pc % 6 == PAWN) pkey ^= zPiece[pc][s];
        if (dl.n < 4) { dl.pc[dl.n] = pc; dl.sq[dl.n] = s; dl.sign[dl.n++] = 1; }
    }
    void remove(int s) {
        int pc = board[s]; bb[pc] ^= BIT(s); occ[pc / 6] ^= BIT(s); occ[2] ^= BIT(s); board[s] = NOPIECE; key ^= zPiece[pc][s]; if (pc % 6 == PAWN) pkey ^= zPiece[pc][s];
        if (dl.n < 4) { dl.pc[dl.n] = pc; dl.sq[dl.n] = s; dl.sign[dl.n++] = -1; }
    }
    int ksq(int c) const { return lsb(bb[c * 6 + KING]); }
};
typedef int16_t Acc[2][NN_H];
static inline void nnAddCol(int16_t *a, const int16_t *w) { for (int i = 0; i < NN_H; i++) a[i] += w[i]; }
static inline void nnSubCol(int16_t *a, const int16_t *w) { for (int i = 0; i < NN_H; i++) a[i] -= w[i]; }
void nnRefreshPersp(const Pos &p, int16_t *a, int persp) {
    int kk = nnKingKey(persp, p.ksq(persp));
    memcpy(a, net->fb, sizeof(int16_t) * NN_H);
    for (int pc = 0; pc < 12; pc++) { U64 b = p.bb[pc]; while (b) nnAddCol(a, &net->fw[nnFeatK(persp, pc, poplsb(b), kk) * NN_H]); }
}
void nnRefresh(const Pos &p, Acc &a) { nnRefreshPersp(p, a[0], 0); nnRefreshPersp(p, a[1], 1); }
// child accumulator from the parent's: apply the moved pieces, or rebuild a side whose king changed bucket
void nnApply(const Pos &parentPos, const Pos &childPos, const Acc &parent, Acc &child, const DirtyList &d) {
    for (int persp = 0; persp < 2; persp++) {
        int kk = nnKingKey(persp, childPos.ksq(persp));
        if (NN_KB > 1 && kk != nnKingKey(persp, parentPos.ksq(persp))) { nnRefreshPersp(childPos, child[persp], persp); continue; }
        const int16_t *ad[4], *sb[4]; int na = 0, ns = 0;
        for (int k = 0; k < d.n; k++) {
            const int16_t *w = &net->fw[nnFeatK(persp, d.pc[k], d.sq[k], kk) * NN_H];
            if (d.sign[k] > 0) ad[na++] = w; else sb[ns++] = w;
        }
        const int16_t *src = parent[persp]; int16_t *dst = child[persp];
        // fused copy + update in one pass (same integer result as copy, then add/sub)
        if (na == 1 && ns == 1) { for (int i = 0; i < NN_H; i++) dst[i] = (int16_t)(src[i] + ad[0][i] - sb[0][i]); }
        else if (na == 1 && ns == 2) { for (int i = 0; i < NN_H; i++) dst[i] = (int16_t)(src[i] + ad[0][i] - sb[0][i] - sb[1][i]); }
        else if (na == 2 && ns == 2) { for (int i = 0; i < NN_H; i++) dst[i] = (int16_t)(src[i] + ad[0][i] + ad[1][i] - sb[0][i] - sb[1][i]); }
        else {
            memcpy(dst, src, sizeof(int16_t) * NN_H);
            for (int k = 0; k < na; k++) nnAddCol(dst, ad[k]);
            for (int k = 0; k < ns; k++) nnSubCol(dst, sb[k]);
        }
    }
}
// sum over i of clamp(a[i], 0, QA)^2 * w[i]   (SCReLU), exact integer result
static inline int64_t nnDot(const int16_t *a, const int16_t *w) {
#ifdef __AVX2__
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(NN_QA);
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < NN_H; i += 16) {
        __m256i v = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i *)(a + i)), zero), qa);
        __m256i vw = _mm256_mullo_epi16(v, _mm256_loadu_si256((const __m256i *)(w + i))); // |v*w| <= 255*127 fits int16
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vw, v));
    }
    __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum)), hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum, 1));
    __m256i s64 = _mm256_add_epi64(lo, hi);
    alignas(32) int64_t t[4]; _mm256_store_si256((__m256i *)t, s64);
    return t[0] + t[1] + t[2] + t[3];
#else
    int64_t sum = 0;
    for (int i = 0; i < NN_H; i++) { int v = min(max((int)a[i], 0), NN_QA); sum += (int32_t)(v * w[i]) * v; }
    return sum;
#endif
}
int nnOut(const Pos &p, const Acc &a) {
    int b = nnBucket(p.occ[2]);
    int64_t sum = nnDot(a[p.side], net->ow[b]) + nnDot(a[p.side ^ 1], net->ow[b] + NN_H);
    sum /= NN_QA;
    return (int)((sum + net->ob[b]) * NN_SCALE / (NN_QA * NN_QB));
}
int nnueEval(const Pos &p) { alignas(32) Acc a; nnRefresh(p, a); return nnOut(p, a); }
void initZobrist() {
    for (auto &a : zPiece) for (auto &x : a) x = rnd();
    zSide = rnd(); for (auto &x : zCastle) x = rnd(); for (auto &x : zEp) x = rnd();
    for (int s = 0; s < 64; s++) castleMask[s] = 15;
    castleMask[4] = 12; castleMask[0] = 13; castleMask[7] = 14;
    castleMask[60] = 3; castleMask[56] = 7; castleMask[63] = 11;
}
void setFen(Pos &p, const string &fen) {
    memset(&p, 0, sizeof p);
    for (int s = 0; s < 64; s++) p.board[s] = NOPIECE;
    istringstream ss(fen); string pl, st, ca, ep; int h = 0;
    ss >> pl >> st >> ca >> ep >> h;
    int r = 7, f = 0;
    for (char c : pl) {
        if (c == '/') { r--; f = 0; }
        else if (isdigit(c)) f += c - '0';
        else { size_t pc = string("PNBRQKpnbrqk").find(c); if (pc != string::npos) p.put((int)pc, r * 8 + f); f++; }
    }
    p.side = (st == "b"); if (p.side) p.key ^= zSide;
    for (char c : ca) { if (c == 'K') p.castle |= 1; if (c == 'Q') p.castle |= 2; if (c == 'k') p.castle |= 4; if (c == 'q') p.castle |= 8; }
    p.key ^= zCastle[p.castle];
    p.ep = -1;
    if (ep.size() == 2) { p.ep = (ep[0] - 'a') + (ep[1] - '1') * 8; p.key ^= zEp[p.ep & 7]; }
    p.half = h;
}
bool attacked(const Pos &p, int s, int by) {
    U64 o = p.occ[2]; int b = by * 6;
    return (pawnAtt[by ^ 1][s] & p.bb[b + PAWN]) || (knightAtt[s] & p.bb[b + KNIGHT]) || (kingAtt[s] & p.bb[b + KING]) ||
           (bAtt(s, o) & (p.bb[b + BISHOP] | p.bb[b + QUEEN])) || (rAtt(s, o) & (p.bb[b + ROOK] | p.bb[b + QUEEN]));
}
static inline bool inCheck(const Pos &p) { return attacked(p, p.ksq(p.side), p.side ^ 1); }

// move: from | to<<6 | promo<<12 | flags<<16 ; flags: 1 ep, 2 castle, 4 double push
#define MV(f, t, pr, fl) ((f) | ((t) << 6) | ((pr) << 12) | ((fl) << 16))
#define FROM(m) ((m) & 63)
#define TO(m) (((m) >> 6) & 63)
#define PROMO(m) (((m) >> 12) & 15)
#define FLAG(m) ((m) >> 16)

bool make(Pos &p, int m) {
    int f = FROM(m), t = TO(m), fl = FLAG(m), us = p.side, pc = p.board[f];
    p.dl.n = 0;
    p.key ^= zCastle[p.castle];
    if (p.ep >= 0) p.key ^= zEp[p.ep & 7];
    p.half++;
    if (p.board[t] != NOPIECE) { p.remove(t); p.half = 0; }
    p.remove(f);
    p.put(PROMO(m) ? PROMO(m) + us * 6 : pc, t);
    if (pc % 6 == PAWN) p.half = 0;
    p.ep = -1;
    if (fl & 1) p.remove(us ? t + 8 : t - 8);
    else if (fl & 4) { p.ep = (f + t) / 2; p.key ^= zEp[p.ep & 7]; }
    else if (fl & 2) {
        int rf, rt;
        if (t == 6) { rf = 7; rt = 5; } else if (t == 2) { rf = 0; rt = 3; } else if (t == 62) { rf = 63; rt = 61; } else { rf = 56; rt = 59; }
        int rk = p.board[rf]; p.remove(rf); p.put(rk, rt);
    }
    p.castle &= castleMask[f] & castleMask[t];
    p.key ^= zCastle[p.castle];
    p.side ^= 1; p.key ^= zSide;
    return !attacked(p, p.ksq(us), p.side);
}

struct MoveList { int m[256]; int sc[256]; int n = 0; void add(int x) { m[n++] = x; } };
void gen(const Pos &p, MoveList &ml, bool capsOnly) {
    int us = p.side, them = us ^ 1, b = us * 6;
    U64 own = p.occ[us], enemy = p.occ[them], all = p.occ[2];
    U64 tgt = capsOnly ? enemy : ~own;
    int fwd = us ? -8 : 8, startR = us ? 6 : 1, promoR = us ? 0 : 7;
    auto promos = [&](int s, int t) {
        ml.add(MV(s, t, QUEEN, 0));
        if (!capsOnly) { ml.add(MV(s, t, KNIGHT, 0)); ml.add(MV(s, t, ROOK, 0)); ml.add(MV(s, t, BISHOP, 0)); }
    };
    U64 pawns = p.bb[b + PAWN];
    while (pawns) {
        int s = poplsb(pawns), t = s + fwd;
        if (!(all & BIT(t))) {
            if (t / 8 == promoR) promos(s, t);
            else if (!capsOnly) {
                ml.add(MV(s, t, 0, 0));
                if (s / 8 == startR && !(all & BIT(t + fwd))) ml.add(MV(s, t + fwd, 0, 4));
            }
        }
        U64 a = pawnAtt[us][s] & enemy;
        while (a) { int t2 = poplsb(a); if (t2 / 8 == promoR) promos(s, t2); else ml.add(MV(s, t2, 0, 0)); }
        if (p.ep >= 0 && (pawnAtt[us][s] & BIT(p.ep))) ml.add(MV(s, p.ep, 0, 1));
    }
    for (int pt = KNIGHT; pt <= KING; pt++) {
        U64 bb = p.bb[b + pt];
        while (bb) { int s = poplsb(bb); U64 a = attacksOf(pt, s, all) & tgt; while (a) ml.add(MV(s, poplsb(a), 0, 0)); }
    }
    if (capsOnly) return;
    if (us == WHITE) {
        if ((p.castle & 1) && !(all & 0x60ULL) && !attacked(p, 4, 1) && !attacked(p, 5, 1)) ml.add(MV(4, 6, 0, 2));
        if ((p.castle & 2) && !(all & 0x0EULL) && !attacked(p, 4, 1) && !attacked(p, 3, 1)) ml.add(MV(4, 2, 0, 2));
    } else {
        if ((p.castle & 4) && !(all & (0x60ULL << 56)) && !attacked(p, 60, 0) && !attacked(p, 61, 0)) ml.add(MV(60, 62, 0, 2));
        if ((p.castle & 8) && !(all & (0x0EULL << 56)) && !attacked(p, 60, 0) && !attacked(p, 59, 0)) ml.add(MV(60, 58, 0, 2));
    }
}
string moveStr(int m) {
    string s; s += char('a' + FROM(m) % 8); s += char('1' + FROM(m) / 8); s += char('a' + TO(m) % 8); s += char('1' + TO(m) / 8);
    if (PROMO(m)) s += "?nbrq"[PROMO(m)];
    return s;
}
U64 perft(const Pos &p, int d) {
    if (!d) return 1;
    MoveList ml; gen(p, ml, false); U64 n = 0;
    for (int i = 0; i < ml.n; i++) { Pos c = p; if (make(c, ml.m[i])) n += perft(c, d - 1); }
    return n;
}

// ---------------- evaluation (tunable parameters) ----------------
U64 fileMask[8], adjMask[8], passedMask[2][64], shieldMask[2][64];
const int PHASE[6] = {0, 1, 1, 2, 4, 0};
const U64 FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;
// parameter layout (each parameter has a middlegame and an endgame value)
enum {
    P_MAT = 0, P_PST = 6, P_PASSED = P_PST + 384, P_PKDIST = P_PASSED + 8, P_PFREE, P_DOUBLED, P_ISOLATED,
    P_MOB, P_ROPEN = P_MOB + 66, P_RSEMI, P_BPAIR, P_SHIELD, P_KOPEN, P_KOPEN2, P_KCENT_C, P_KCENT_N, P_TEMPO,
    P_KATT1, P_KS, P_PTHREAT = P_KS + 40, NPARAM
};
const int MOBOFF[6] = {0, 0, 9, 23, 38, 0}; // knight 0..8, bishop 0..13, rook 0..14, queen 0..27
int PM[NPARAM], PE[NPARAM];
#if __has_include("tuned.h")
#include "tuned.h"
#define HAVE_TUNED 1
#endif
struct Trace { int16_t coef[NPARAM]; int phase, scale; };

void initEval() {
    for (int f = 0; f < 8; f++) fileMask[f] = FILE_A << f;
    for (int f = 0; f < 8; f++) adjMask[f] = (f > 0 ? fileMask[f - 1] : 0) | (f < 7 ? fileMask[f + 1] : 0);
    for (int s = 0; s < 64; s++) {
        int r = s / 8, f = s % 8;
        U64 files = fileMask[f] | adjMask[f];
        for (int rr = 0; rr < 8; rr++) {
            if (rr > r) passedMask[0][s] |= files & (0xFFULL << (rr * 8));
            if (rr < r) passedMask[1][s] |= files & (0xFFULL << (rr * 8));
        }
        if (r < 6) shieldMask[0][s] = files & ((0xFFULL << ((r + 1) * 8)) | (0xFFULL << ((r + 2) * 8)));
        if (r > 1) shieldMask[1][s] = files & ((0xFFULL << ((r - 1) * 8)) | (0xFFULL << ((r - 2) * 8)));
    }
#ifdef HAVE_TUNED
    if (TUNED_NP == NPARAM) { memcpy(PM, TUNED_MG, sizeof PM); memcpy(PE, TUNED_EG, sizeof PE); return; }
#endif
    // hand-written defaults (the starting point for tuning)
    const int MGV[6] = {82, 337, 365, 477, 1025, 0}, EGV[6] = {94, 281, 297, 512, 936, 0};
    for (int pt = 0; pt < 6; pt++) { PM[P_MAT + pt] = MGV[pt]; PE[P_MAT + pt] = EGV[pt]; }
    for (int s = 0; s < 64; s++) {
        int r = s / 8, f = s % 8, c = (int)((3.5 - fabs(f - 3.5)) + (3.5 - fabs(r - 3.5)) - 1);
        int mg[6], eg[6];
        mg[PAWN] = (r - 1) * 4 + ((f == 3 || f == 4) ? (r == 3 || r == 4 ? 20 : r == 2 ? 6 : 0) : 0); eg[PAWN] = (r - 1) * 8;
        mg[KNIGHT] = c * 8 - 24; eg[KNIGHT] = c * 6 - 18;
        mg[BISHOP] = c * 4 - 12; eg[BISHOP] = c * 4 - 12;
        mg[ROOK] = (r == 6 ? 20 : 0) + ((f == 3 || f == 4) ? 5 : 0); eg[ROOK] = (r == 6 ? 10 : 0);
        mg[QUEEN] = c * 2 - 6; eg[QUEEN] = c * 5 - 15;
        mg[KING] = r == 0 ? ((f <= 2 || f >= 6) ? 20 : -5) : r == 1 ? -15 : -40; eg[KING] = c * 10 - 30;
        for (int pt = 0; pt < 6; pt++) { PM[P_PST + pt * 64 + s] = mg[pt]; PE[P_PST + pt * 64 + s] = eg[pt]; }
    }
    const int passMg[8] = {0, 5, 10, 15, 30, 50, 80, 0}, passEg[8] = {0, 10, 15, 25, 50, 85, 130, 0};
    for (int i = 0; i < 8; i++) { PM[P_PASSED + i] = passMg[i]; PE[P_PASSED + i] = passEg[i]; }
    PE[P_PKDIST] = 2; PE[P_PFREE] = 4;
    PM[P_DOUBLED] = -8; PE[P_DOUBLED] = -16; PM[P_ISOLATED] = -10; PE[P_ISOLATED] = -14;
    const int mobMg[6] = {0, 4, 5, 2, 1, 0}, mobEg[6] = {0, 4, 5, 4, 2, 0}, mobOff[6] = {0, 4, 6, 7, 13, 0}, mobMax[6] = {0, 8, 13, 14, 27, 0};
    for (int pt = KNIGHT; pt <= QUEEN; pt++)
        for (int n = 0; n <= mobMax[pt]; n++) { PM[P_MOB + MOBOFF[pt] + n] = (n - mobOff[pt]) * mobMg[pt]; PE[P_MOB + MOBOFF[pt] + n] = (n - mobOff[pt]) * mobEg[pt]; }
    PM[P_ROPEN] = 25; PE[P_ROPEN] = 10; PM[P_RSEMI] = 12; PE[P_RSEMI] = 5;
    PM[P_BPAIR] = 30; PE[P_BPAIR] = 50; PM[P_SHIELD] = 12;
    PM[P_KOPEN] = -18; PM[P_KOPEN2] = -10; PM[P_KCENT_C] = -10; PM[P_KCENT_N] = -35;
    PM[P_TEMPO] = 10; PM[P_KATT1] = 2;
    for (int n = 0; n < 40; n++) PM[P_KS + n] = min(n * n / 3, 500);
}
static inline int dist(int a, int b) { return max(abs(a / 8 - b / 8), abs(a % 8 - b % 8)); }

int evalNoise = 0; U64 noiseSeed = 0;
int lastBest, lastScore, lastDepth; U64 lastNodes;
template <bool TRC> int evalT(const Pos &p, Trace *tr) {
    int mg[2] = {0, 0}, eg[2] = {0, 0}, phase = 0, kAtt[2] = {0, 0}, kAttN[2] = {0, 0};
#define ADD(c, idx, k) do { int _i = (idx), _k = (k); mg[c] += PM[_i] * _k; eg[c] += PE[_i] * _k; if (TRC) tr->coef[_i] += (c) ? -_k : _k; } while (0)
    U64 pw = p.bb[PAWN], pb = p.bb[6 + PAWN], all = p.occ[2];
    U64 pAttBy[2] = {((pw << 7) & ~FILE_H) | ((pw << 9) & ~FILE_A), ((pb >> 9) & ~FILE_H) | ((pb >> 7) & ~FILE_A)};
    int ks[2] = {p.ksq(0), p.ksq(1)};
    U64 zone[2] = {kingAtt[ks[0]] | BIT(ks[0]), kingAtt[ks[1]] | BIT(ks[1])};
    for (int pc = 0; pc < 12; pc++) {
        int c = pc / 6, pt = pc % 6;
        U64 ownPawns = c ? pb : pw, oppPawns = c ? pw : pb;
        U64 bb = p.bb[pc];
        while (bb) {
            int s = poplsb(bb), f = s % 8, rs = c ? s ^ 56 : s;
            if (pt != KING) ADD(c, P_MAT + pt, 1);
            ADD(c, P_PST + pt * 64 + rs, 1);
            phase += PHASE[pt];
            if (pt == PAWN) {
                if (!(passedMask[c][s] & oppPawns)) {
                    int rr = rs / 8;
                    ADD(c, P_PASSED + rr, 1);
                    ADD(c, P_PKDIST, rr * (dist(ks[c ^ 1], s) - dist(ks[c], s)));
                    if (!(passedMask[c][s] & fileMask[f] & all)) ADD(c, P_PFREE, rr);
                }
                if (fileMask[f] & ownPawns & ~BIT(s)) ADD(c, P_DOUBLED, 1);
                if (!(adjMask[f] & ownPawns)) ADD(c, P_ISOLATED, 1);
            } else if (pt != KING) {
                U64 a = attacksOf(pt, s, all);
                ADD(c, P_MOB + MOBOFF[pt] + popcnt(a & ~p.occ[c] & ~pAttBy[c ^ 1]), 1);
                U64 hit = a & zone[c ^ 1];
                if (hit) { kAttN[c]++; kAtt[c] += (pt == QUEEN ? 5 : pt == ROOK ? 3 : 2) * popcnt(hit); }
                if (pt == ROOK) {
                    if (!(fileMask[f] & (pw | pb))) ADD(c, P_ROPEN, 1);
                    else if (!(fileMask[f] & ownPawns)) ADD(c, P_RSEMI, 1);
                }
            }
        }
    }
    for (int c = 0; c < 2; c++) {
        if (popcnt(p.bb[c * 6 + BISHOP]) >= 2) ADD(c, P_BPAIR, 1);
        if (kAttN[c] >= 2) ADD(c, P_KS + min(kAtt[c], 39), 1);
        else if (kAtt[c]) ADD(c, P_KATT1, kAtt[c]);
        int ownK = ks[c], rel = c ? 7 - ownK / 8 : ownK / 8;
        if (rel <= 1) ADD(c, P_SHIELD, popcnt(shieldMask[c][ownK] & p.bb[c * 6 + PAWN]));
        if (p.bb[(c ^ 1) * 6 + QUEEN]) {
            U64 own = p.bb[c * 6 + PAWN], opp = p.bb[(c ^ 1) * 6 + PAWN]; int kf = ownK % 8;
            for (int f = max(0, kf - 1); f <= min(7, kf + 1); f++)
                if (!(fileMask[f] & own)) { ADD(c, P_KOPEN, 1); if (!(fileMask[f] & opp)) ADD(c, P_KOPEN2, 1); }
            if (kf >= 2 && kf <= 5) ADD(c, (p.castle & (c ? 12 : 3)) ? P_KCENT_C : P_KCENT_N, 1);
        }
        U64 targets = p.occ[c ^ 1] & ~p.bb[(c ^ 1) * 6 + PAWN] & ~p.bb[(c ^ 1) * 6 + KING];
        if (pAttBy[c] & targets) ADD(c, P_PTHREAT, popcnt(pAttBy[c] & targets));
    }
    ADD(p.side, P_TEMPO, 1);
#undef ADD
    if (phase > 24) phase = 24;
    int mgS = mg[0] - mg[1], egS = eg[0] - eg[1];
    int s = (mgS * phase + egS * (24 - phase)) / 24, scale = 1;
    // drawish: side ahead without pawns and with a tiny material edge
    int strong = s > 0 ? 0 : 1;
    if (!p.bb[strong * 6 + PAWN]) {
        int matS = 0, matW = 0;
        for (int pt = KNIGHT; pt <= QUEEN; pt++) { matS += popcnt(p.bb[strong * 6 + pt]) * PM[P_MAT + pt]; matW += popcnt(p.bb[(strong ^ 1) * 6 + pt]) * PM[P_MAT + pt]; }
        if (matS - matW < 400) { s /= 8; scale = 8; }
    }
    if (TRC) { tr->phase = phase; tr->scale = scale; }
    if (evalNoise) { U64 h = (p.key ^ noiseSeed) * 0x9E3779B97F4A7C15ULL; s += (int)((h >> 40) % (2 * evalNoise + 1)) - evalNoise; }
    return p.side ? -s : s;
}
int postEval(const Pos &p, int s);
int evaluate(const Pos &p) {
    if (!net) return evalT<false>(p, nullptr);
    return postEval(p, nnueEval(p));
}
int postEval(const Pos &p, int s) {
    if (evalNoise) { U64 h = (p.key ^ noiseSeed) * 0x9E3779B97F4A7C15ULL; s += (int)((h >> 40) % (2 * evalNoise + 1)) - evalNoise; }
    return max(-MATE_BOUND + 1, min(MATE_BOUND - 1, s));
}

// ---------------- search ----------------
struct TTE { U64 key; int move; int16_t score, eval; int8_t depth; uint8_t flag, age; };
vector<TTE> tt; U64 ttMask; uint8_t ttAge = 0;
void ttResize(int mb) { size_t n = 1; while (n * 2 * sizeof(TTE) <= ((size_t)mb << 20)) n *= 2; tt.assign(n, TTE()); ttMask = n - 1; }
static inline int toTT(int s, int ply) { return s >= MATE_BOUND ? s + ply : s <= -MATE_BOUND ? s - ply : s; }
static inline int fromTT(int s, int ply) { return s >= MATE_BOUND ? s - ply : s <= -MATE_BOUND ? s + ply : s; }
static inline void ttStore(TTE &e, U64 key, int move, int score, int eval, int depth, int flag) {
    // depth-preferred replacement with aging; always keep the move when the entry is the same position
    if (e.key != key ? (e.age != ttAge || depth >= e.depth - 2) : (depth >= e.depth - 2 || flag == 3)) {
        if (move || e.key != key) e.move = move;
        e.key = key; e.score = (int16_t)score; e.eval = (int16_t)eval; e.depth = (int8_t)depth; e.flag = (uint8_t)flag; e.age = ttAge;
    }
}

static inline TTE &ttEntry(U64 key) {
#ifdef TTBUCKET
    size_t i = (size_t)(key & ttMask) & ~(size_t)1; TTE &a = tt[i], &b = tt[i + 1];
    if (a.key == key) return a;
    if (b.key == key) return b;
    int va = a.depth - (a.age != ttAge ? 64 : 0), vb = b.depth - (b.age != ttAge ? 64 : 0); // replace the older / shallower one
    return va <= vb ? a : b;
#else
    return tt[key & ttMask];
#endif
}
atomic<bool> stopFlag(false);
chrono::steady_clock::time_point startT;
long long softLimit, hardLimit; bool timed;
int lmrT[64][64];
#ifndef PARAMS_FILE
#define PARAMS_FILE "search_params.h"
#endif
#ifdef TUNE
struct TParam { const char *name; int *v; int lo, hi; };
vector<TParam> &tparams() { static vector<TParam> t; return t; }
struct TReg { TReg(const char *n, int *v, int lo, int hi) { tparams().push_back({n, v, lo, hi}); } };
#define P(n, d, lo, hi) int n = d; static TReg n##_reg(#n, &n, lo, hi);
#else
#define P(n, d, lo, hi) constexpr int n = d;
#endif
#include PARAMS_FILE
#undef P
void initLmr() { for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmrT[d][m] = (int)(LMR_B / 100.0 + log(d) * log(m) / (LMR_DV / 100.0)); }
U64 keyStack[8192]; int base;   // game history (shared, read-only while searching)
U64 nodeLimit = 0;
const int seeVal[6] = {100, 320, 330, 500, 900, 20000};
long long elapsed() { return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - startT).count(); }

U64 attackersTo(const Pos &p, int s, U64 o) {
    return (pawnAtt[1][s] & p.bb[PAWN]) | (pawnAtt[0][s] & p.bb[6 + PAWN]) | (knightAtt[s] & (p.bb[KNIGHT] | p.bb[6 + KNIGHT])) |
           (kingAtt[s] & (p.bb[KING] | p.bb[6 + KING])) |
           (bAtt(s, o) & (p.bb[BISHOP] | p.bb[6 + BISHOP] | p.bb[QUEEN] | p.bb[6 + QUEEN])) |
           (rAtt(s, o) & (p.bb[ROOK] | p.bb[6 + ROOK] | p.bb[QUEEN] | p.bb[6 + QUEEN]));
}
int see(const Pos &p, int m) {
    int f = FROM(m), t = TO(m);
    if (FLAG(m) & 2) return 0;
    int gain[32], d = 0; U64 occ = p.occ[2];
    gain[0] = (FLAG(m) & 1) ? 100 : (p.board[t] == NOPIECE ? 0 : seeVal[p.board[t] % 6]);
    if (FLAG(m) & 1) occ ^= BIT(p.side ? t + 8 : t - 8);
    int piece = p.board[f] % 6, side = p.side; U64 from = BIT(f);
    do {
        d++; gain[d] = seeVal[piece] - gain[d - 1];
        if (max(-gain[d - 1], gain[d]) < 0) break;
        occ ^= from; side ^= 1;
        U64 att = attackersTo(p, t, occ) & occ & p.occ[side];
        from = 0;
        for (int pt = PAWN; pt <= KING; pt++) { U64 b = att & p.bb[side * 6 + pt]; if (b) { from = b & (0 - b); piece = pt; break; } }
    } while (from && d < 31);
    while (--d) gain[d - 1] = -max(-gain[d - 1], gain[d]);
    return gain[0];
}
static inline bool isCapture(const Pos &p, int m) { return p.board[TO(m)] != NOPIECE || (FLAG(m) & 1); }
static inline int victim(const Pos &p, int m) { return (FLAG(m) & 1) ? PAWN : p.board[TO(m)] % 6; }

#ifdef SYZYGY
// Syzygy endgame tablebases via Fathom (MIT, third_party/Fathom)
#include "third_party/Fathom/src/tbprobe.h"
bool tbOn = false; const int TB_WIN_SCORE = 29000; // below MATE_BOUND, so it is not reported as a mate
static inline unsigned tbProbeWDL(const Pos &p) {
    if (!tbOn || p.castle || p.half || popcnt(p.occ[2]) > (int)TB_LARGEST) return TB_RESULT_FAILED;
    U64 K = p.bb[KING] | p.bb[KING + 6], Q = p.bb[QUEEN] | p.bb[QUEEN + 6], R = p.bb[ROOK] | p.bb[ROOK + 6];
    U64 B = p.bb[BISHOP] | p.bb[BISHOP + 6], N = p.bb[KNIGHT] | p.bb[KNIGHT + 6], P = p.bb[PAWN] | p.bb[PAWN + 6];
    return tb_probe_wdl(p.occ[WHITE], p.occ[BLACK], K, Q, R, B, N, P, 0, 0, p.ep >= 0 ? p.ep : 0, p.side == WHITE);
}
#endif
bool insufficient(const Pos &p) {
    if (p.bb[PAWN] | p.bb[6 + PAWN] | p.bb[ROOK] | p.bb[6 + ROOK] | p.bb[QUEEN] | p.bb[6 + QUEEN]) return false;
    return popcnt(p.occ[2]) <= 3;
}
static inline void histUpdate(int &h, int bonus) { h += bonus - h * abs(bonus) / 16384; }
static inline void histUp16(int16_t &h, int bonus) { int v = h; v += bonus - v * abs(bonus) / 16384; h = (int16_t)v; }
static inline int pick(MoveList &ml, int i) {
    int b = i;
    for (int j = i + 1; j < ml.n; j++) if (ml.sc[j] > ml.sc[b]) b = j;
    swap(ml.m[i], ml.m[b]); swap(ml.sc[i], ml.sc[b]);
    return ml.m[i];
}

// One search thread. Lazy SMP: every worker searches the same root and they share only the hash table.
struct Worker {
    int id = 0; U64 nodes = 0, tbHits = 0; int seldepth = 0;
    int bestMove = 0, score = 0, depthDone = 0;
    int dext[MAXPLY + 4]; int killers[MAXPLY][2], hist[2][64][64], pv[MAXPLY][MAXPLY], pvLen[MAXPLY], evalStack[MAXPLY];
    int counterMove[12][64], capHist[12][64][6];
    int16_t contHist[12][64][12][64];
    int mvPiece[MAXPLY + 4], mvTo[MAXPLY + 4], exclMove[MAXPLY + 2]; bool cutA[MAXPLY + 4] = {}; // move made at ply is stored at index ply + 2
    U64 keyStack[8192 + MAXPLY];
    int corr[2][16384]; // learned eval correction per pawn structure, x256
    int ccorr[12][64];  // CONTCORR: correction per previous move (piece, to square), x256
    int cutCnt[MAXPLY + 4]; // CUTCNT: beta cutoffs among the children of a node
    inline int corrected(const Pos &p, int raw, int ply = -1) {
#ifdef CORRHIST
        if (raw == -INF) return raw;
        int c = corr[p.side][p.pkey & 16383] / 256;
#ifdef CONTCORR
        if (ply >= 0 && mvPiece[ply + 1] >= 0) c += ccorr[mvPiece[ply + 1]][mvTo[ply + 1]] / 256;
#endif
        return max(-MATE_BOUND + 1, min(MATE_BOUND - 1, raw + c));
#else
        return raw;
#endif
    }
    alignas(32) Acc accS[MAXPLY + 4]; uint8_t accReady[MAXPLY + 4]; DirtyList dirtyS[MAXPLY + 4]; const Pos *posS[MAXPLY + 4];
    void refreshAcc(int ply, const Pos &p) { if (net) nnRefresh(p, accS[ply]); accReady[ply] = 1; posS[ply] = &p; }
    inline void markChild(int ply, const Pos &c) { accReady[ply] = 0; dirtyS[ply] = c.dl; posS[ply] = &c; }
    inline void markNull(int ply, const Pos &c) { accReady[ply] = 0; dirtyS[ply].n = 0; posS[ply] = &c; }
    void ensureAcc(int ply) { if (accReady[ply]) return; ensureAcc(ply - 1); nnApply(*posS[ply - 1], *posS[ply], accS[ply - 1], accS[ply], dirtyS[ply]); accReady[ply] = 1; }
    inline int evalAt(const Pos &p, int ply) { if (!net) return evaluate(p); ensureAcc(ply); return postEval(p, nnOut(p, accS[ply])); }

    void clear() { memset(corr, 0, sizeof corr); memset(ccorr, 0, sizeof ccorr); memset(hist, 0, sizeof hist); memset(counterMove, 0, sizeof counterMove); memset(capHist, 0, sizeof capHist); memset(contHist, 0, sizeof contHist); memset(killers, 0, sizeof killers); }
    inline void checkTime() { if (id == 0 && ((timed && elapsed() >= hardLimit) || (nodeLimit && nodes >= nodeLimit))) stopFlag = true; }
    bool isRep(const Pos &p, int ply) {
        int idx = base + ply;
        for (int i = idx - 2; i >= 0 && i >= idx - p.half; i -= 2) if (keyStack[i] == p.key) return true;
        return false;
    }
    inline int quietScore(const Pos &p, int m, int ply) {
        int pc = p.board[FROM(m)], to = TO(m), s = hist[p.side][FROM(m)][to];
        int p1 = mvPiece[ply + 1], p2 = mvPiece[ply];
        if (p1 >= 0) s += contHist[p1][mvTo[ply + 1]][pc][to];
        if (p2 >= 0) s += contHist[p2][mvTo[ply]][pc][to];
        return s;
    }
    void scoreMoves(const Pos &p, MoveList &ml, int ttMove, int ply, bool qs) {
        int p1 = mvPiece[ply + 1], cm = p1 >= 0 ? counterMove[p1][mvTo[ply + 1]] : 0;
        for (int i = 0; i < ml.n; i++) {
            int m = ml.m[i], &sc = ml.sc[i];
            if (m == ttMove) sc = 1 << 30;
            else if (isCapture(p, m)) {
                int v = victim(p, m), h = capHist[p.board[FROM(m)]][TO(m)][v];
                sc = (qs || see(p, m) >= 0) ? (1 << 28) + v * 20000 + h : -(1 << 20) + v * 20000 + h;
            } else if (PROMO(m)) sc = (1 << 27) + PROMO(m);
            else if (m == killers[ply][0]) sc = 1 << 26;
            else if (m == killers[ply][1]) sc = (1 << 26) - 1;
            else if (m == cm) sc = (1 << 26) - 2;
            else sc = quietScore(p, m, ply);
        }
    }

    int qsearch(Pos &p, int alpha, int beta, int ply) {
        pvLen[ply] = ply;
        if ((++nodes & 2047) == 0) checkTime();
        if (stopFlag) return 0;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAXPLY - 1) return evalAt(p, ply);
        bool chk = inCheck(p);
        TTE &e = ttEntry(p.key); int ttMove = 0; bool ttHit = e.key == p.key;
        if (ttHit) {
            ttMove = e.move; int s = fromTT(e.score, ply);
            if (e.flag == 3 || (e.flag == 2 && s >= beta) || (e.flag == 1 && s <= alpha)) return s;
        }
        int best = -INF, stand = -INF, rawStand = -INF, origAlpha = alpha, bestMove = 0;
        if (!chk) {
            rawStand = ttHit && e.eval > -INF ? e.eval : evalAt(p, ply); stand = corrected(p, rawStand); best = stand;
            if (best >= beta) return best;
            if (best > alpha) alpha = best;
        }
        MoveList ml; gen(p, ml, !chk); scoreMoves(p, ml, ttMove, ply, true);
        int legal = 0;
        for (int i = 0; i < ml.n; i++) {
            int m = pick(ml, i);
            if (!chk) {
                if (!PROMO(m) && stand + seeVal[victim(p, m)] + QS_FUT <= alpha) continue;
                if (see(p, m) < 0) continue;
            }
            Pos c = p; if (!make(c, m)) continue;
            markChild(ply + 1, c);
            legal++;
            int s = -qsearch(c, -beta, -alpha, ply + 1);
            if (stopFlag) return 0;
            if (s > best) { best = s; if (s > alpha) { alpha = s; bestMove = m; if (s >= beta) break; } }
        }
        if (chk && !legal) return -MATE + ply;
        ttStore(e, p.key, bestMove, toTT(best, ply), chk ? -INF : rawStand, 0, best >= beta ? 2 : (best > origAlpha ? 3 : 1));
        return best;
    }

    int search(Pos &p, int alpha, int beta, int depth, int ply, bool doNull) {
        pvLen[ply] = ply;
        bool pvNode = beta - alpha > 1;
        int excl = exclMove[ply];
        if (ply >= MAXPLY - 1) return evalAt(p, ply);
        bool chk = inCheck(p);
        if (chk && !excl) depth++;
        if (depth <= 0) return qsearch(p, alpha, beta, ply);
        if ((++nodes & 2047) == 0) checkTime();
        if (stopFlag) return 0;
        if (ply > seldepth) seldepth = ply;
        if (ply) {
            if (p.half >= 100 || isRep(p, ply) || insufficient(p)) return 0;
            alpha = max(alpha, -MATE + ply); beta = min(beta, MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        TTE &e = ttEntry(p.key);
        bool ttHit = e.key == p.key;
        int ttMove = ttHit ? e.move : 0, ttScore = ttHit ? fromTT(e.score, ply) : 0, ttDepth = ttHit ? e.depth : -1, ttFlag = ttHit ? e.flag : 0;
        if (ttHit && !pvNode && !excl && ttDepth >= depth) {
            if (ttFlag == 3 || (ttFlag == 2 && ttScore >= beta) || (ttFlag == 1 && ttScore <= alpha)) return ttScore;
        }
#ifdef SYZYGY
        if (ply && !excl) {
            unsigned w = tbProbeWDL(p);
            if (w != TB_RESULT_FAILED) {
                tbHits++;
                int s = w == TB_WIN ? TB_WIN_SCORE - ply : w == TB_LOSS ? -TB_WIN_SCORE + ply : w == TB_CURSED_WIN ? 1 : w == TB_BLESSED_LOSS ? -1 : 0;
                int fl = w == TB_WIN ? 2 : w == TB_LOSS ? 1 : 3; // win: lower bound, loss: upper bound, draw: exact
                if (fl == 3 || (fl == 2 && s >= beta) || (fl == 1 && s <= alpha)) {
                    ttStore(e, p.key, 0, s, -INF, min(MAXPLY - 1, depth + 6), fl);
                    return s;
                }
            }
        }
#endif
        int rawEv = chk ? -INF : (ttHit && e.eval > -INF ? e.eval : evalAt(p, ply));
        int ev = corrected(p, rawEv, ply);
        evalStack[ply] = ev;
        bool cutNode = cutA[ply] && !pvNode;
#ifdef TTEV
        if (!chk && ttHit && abs(ttScore) < MATE_BOUND && ((ttFlag == 2 && ttScore > ev) || (ttFlag == 1 && ttScore < ev))) ev = ttScore;
#endif
        bool improving = !chk && ply >= 2 && ev > evalStack[ply - 2];
        killers[ply + 1][0] = killers[ply + 1][1] = 0; cutCnt[ply + 1] = 0;
        if (!ply) dext[0] = 0;
        if (!pvNode && !chk && !excl) {
            // reverse futility
            if (depth <= RFP_D && ev - RFP_M * (depth - improving) >= beta && abs(beta) < MATE_BOUND) return ev;
            // null move
            if (doNull && depth >= 3 && ev >= beta && (p.occ[p.side] & ~p.bb[p.side * 6 + PAWN] & ~p.bb[p.side * 6 + KING])) {
                int R = NMP_B + depth / NMP_DD + min((ev - beta) / NMP_ED, 3);
                Pos c = p; c.side ^= 1; c.key ^= zSide; markNull(ply + 1, c);
                if (c.ep >= 0) { c.key ^= zEp[c.ep & 7]; c.ep = -1; }
                c.half = 0;
                keyStack[base + ply + 1] = c.key;
                mvPiece[ply + 2] = -1; cutA[ply + 1] = !cutNode;
                int s = -search(c, -beta, -beta + 1, depth - 1 - R, ply + 1, false);
                if (stopFlag) return 0;
                if (s >= beta) return s >= MATE_BOUND ? beta : s;
            }
            // razoring
            if (depth <= 3 && ev + RAZ_M * depth < alpha) {
                int s = qsearch(p, alpha, alpha + 1, ply);
                if (s <= alpha) return s;
            }
#ifdef PROBCUT
            int pcBeta = beta + PC_M;
            if (depth >= 5 && abs(beta) < MATE_BOUND && !(ttHit && ttDepth >= depth - 3 && ttScore < pcBeta)) {
                MoveList pl; gen(p, pl, true); scoreMoves(p, pl, ttMove, ply, true);
                for (int i = 0; i < pl.n; i++) {
                    int m = pick(pl, i);
                    if (!isCapture(p, m) && !PROMO(m)) continue;
                    if (see(p, m) < pcBeta - ev) continue;
                    Pos c = p; if (!make(c, m)) continue;
                    markChild(ply + 1, c);
                    keyStack[base + ply + 1] = c.key;
                    mvPiece[ply + 2] = p.board[FROM(m)]; mvTo[ply + 2] = TO(m);
                    int s = -qsearch(c, -pcBeta, -pcBeta + 1, ply + 1);
                    if (s >= pcBeta) { cutA[ply + 1] = !cutNode; s = -search(c, -pcBeta, -pcBeta + 1, depth - 4, ply + 1, true); }
                    if (stopFlag) return 0;
                    if (s >= pcBeta) { ttStore(e, p.key, m, toTT(s, ply), rawEv, depth - 3, 2); return s; }
                }
            }
#endif
        }
        if (depth >= 4 && !ttMove && !excl) depth--; // internal iterative reduction
#ifdef CUTNODE
        if (cutNode && depth >= 7 && !ttMove && !excl) depth--;
#endif
        MoveList ml; gen(p, ml, false); scoreMoves(p, ml, ttMove, ply, false);
        int best = -INF, bestM = 0, legal = 0, origAlpha = alpha, quiets[64], nq = 0, caps[32], ncap = 0;
        for (int i = 0; i < ml.n; i++) {
            int m = pick(ml, i);
            if (m == excl) continue;
            bool quiet = !isCapture(p, m) && !PROMO(m);
            int qhist = quiet ? quietScore(p, m, ply) : 0;
            if (ply && best > -MATE_BOUND && !chk) {
                if (quiet) {
                    if (!pvNode && depth <= 8 && nq >= (LMP_B + depth * depth) / (2 - improving)) continue;
                    if (!pvNode && depth <= 8 && ev + FUT_B + FUT_M * depth <= alpha) continue;
                    if (depth <= 3 && qhist < -HP_M * depth) continue;
#ifdef QSEE
                    if (depth <= 8 && see(p, m) < -QSEE_M * depth * depth) continue;
#endif
                } else if (depth <= 6 && ml.sc[i] < 0 && see(p, m) < -SEEC_M * depth) continue;
            }
            // singular extension: is the hash move much better than every alternative?
            int ext = 0;
            if (ply && m == ttMove && !excl && depth >= SE_D && ttDepth >= depth - 3 && (ttFlag & 2) && abs(ttScore) < MATE_BOUND) {
                int sBeta = ttScore - SE_M * depth / 16;
                exclMove[ply] = m; cutA[ply] = cutNode;
                int s = search(p, sBeta - 1, sBeta, (depth - 1) / 2, ply, false);
                exclMove[ply] = 0;
                if (stopFlag) return 0;
#ifdef SPACK
                if (s < sBeta) ext = (!pvNode && s < sBeta - 25 && dext[ply] < 6) ? 2 : 1;
                else if (sBeta >= beta) return sBeta;
                else if (ttScore >= beta) ext = -1; // negative extension: hash move not singular, others also good
#else
                if (s < sBeta) ext = 1;
                else if (sBeta >= beta) return sBeta; // multi-cut: several moves beat beta
#endif
            }
            Pos c = p; if (!make(c, m)) continue;
            markChild(ply + 1, c);
            legal++;
            keyStack[base + ply + 1] = c.key;
            mvPiece[ply + 2] = p.board[FROM(m)]; mvTo[ply + 2] = TO(m);
            int nd = depth - 1 + ext, s; dext[ply + 1] = dext[ply] + (ext >= 2);
            if (legal == 1) { cutA[ply + 1] = !pvNode && !cutNode; s = -search(c, -beta, -alpha, nd, ply + 1, true); }
            else {
                int r = 0;
                if (depth >= 3 && quiet) {
                    r = lmrT[min(depth, 63)][min(legal, 63)];
                    r -= pvNode; r += !improving;
                    if (m == killers[ply][0] || m == killers[ply][1]) r--;
                    r -= qhist / LMR_H;
                    if (inCheck(c)) r--;
#ifdef CUTNODE
                    r += cutNode;
#endif
#ifdef SPACK
                    if (ttMove && (isCapture(p, ttMove) || PROMO(ttMove))) r++;
#endif
#ifdef CUTCNT
                    if (cutCnt[ply + 1] > 3) r++;
#endif
                    r = max(0, min(r, nd - 1));
                }
#ifdef SPACK
                else if (depth >= 3 && !pvNode && legal > 3) { // late captures: reduce a bit
                    r = lmrT[min(depth, 63)][min(legal, 63)] / 2 + (ml.sc[i] < 0);
                    r = max(0, min(r, nd - 1));
                }
#endif
                cutA[ply + 1] = true;
                s = -search(c, -alpha - 1, -alpha, nd - r, ply + 1, true);
                if (s > alpha && r > 0) {
#ifdef DEEPER
                    nd += (s > best + 43 + 2 * nd) - (s < best + 9); // re-search deeper if the reduced search was far above, shallower if barely
#endif
                    cutA[ply + 1] = !cutNode; s = -search(c, -alpha - 1, -alpha, nd, ply + 1, true);
                }
                if (s > alpha && s < beta) { cutA[ply + 1] = false; s = -search(c, -beta, -alpha, nd, ply + 1, true); }
            }
            if (stopFlag) return 0;
            if (quiet && nq < 64) quiets[nq++] = m;
            else if (!quiet && ncap < 32) caps[ncap++] = m;
            if (s > best) {
                best = s;
                if (s > alpha) {
                    alpha = s; bestM = m;
                    pv[ply][ply] = m;
                    for (int j = ply + 1; j < pvLen[ply + 1]; j++) pv[ply][j] = pv[ply + 1][j];
                    pvLen[ply] = max(pvLen[ply + 1], ply + 1);
                    if (s >= beta) {
                        int bonus = min(HB_M * depth * depth + HB_A * depth, HB_MAX);
                        if (quiet) {
                            if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                            int p1 = mvPiece[ply + 1]; if (p1 >= 0) counterMove[p1][mvTo[ply + 1]] = m;
                            for (int j = 0; j < nq; j++) {
                                int q = quiets[j], b = q == m ? bonus : -bonus, pc = p.board[FROM(q)];
                                histUpdate(hist[p.side][FROM(q)][TO(q)], b);
                                if (p1 >= 0) histUp16(contHist[p1][mvTo[ply + 1]][pc][TO(q)], b);
                                if (mvPiece[ply] >= 0) histUp16(contHist[mvPiece[ply]][mvTo[ply]][pc][TO(q)], b);
                            }
                        } else for (int j = 0; j < ncap; j++) {
                            int q = caps[j];
                            histUpdate(capHist[p.board[FROM(q)]][TO(q)][victim(p, q)], q == m ? bonus : -bonus);
                        }
                        cutCnt[ply]++;
                        break;
                    }
                }
            }
        }
        if (!legal) return excl ? alpha : (chk ? -MATE + ply : 0);
        int bound = best >= beta ? 2 : (best > origAlpha ? 3 : 1);
#ifdef CORRHIST
        if (!excl && !chk && (!bestM || (!isCapture(p, bestM) && !PROMO(bestM))) && !(bound == 2 && best <= ev) && !(bound == 1 && best >= ev) && abs(best) < MATE_BOUND) {
            int &c = corr[p.side][p.pkey & 16383], w = min(16, depth + 1);
            c = (c * (256 - w) + (best - rawEv) * 256 * w) / 256;
            c = max(-256 * 64, min(256 * 64, c));
#ifdef CONTCORR
            if (mvPiece[ply + 1] >= 0) { // learns what the pawn table still misses
                int &cc = ccorr[mvPiece[ply + 1]][mvTo[ply + 1]];
                cc = (cc * (256 - w) + (best - rawEv - c / 256) * 256 * w) / 256;
                cc = max(-256 * 32, min(256 * 32, cc));
            }
#endif
        }
#endif
        if (!excl) ttStore(e, p.key, bestM, toTT(best, ply), rawEv, depth, bound);
        return best;
    }

    // iterative deepening; the main worker (id 0) reports and manages time, helpers just fill the hash table
    void iterate(const Pos &rootPos, int maxD);
};
vector<unique_ptr<Worker>> workers; int numThreads = 1;
U64 totalNodes() { U64 n = 0; for (auto &w : workers) n += w->nodes; return n; }
void clearHeuristics() { for (auto &w : workers) w->clear(); }
void ensureWorkers() {
    while ((int)workers.size() < numThreads) { workers.push_back(make_unique<Worker>()); workers.back()->id = (int)workers.size() - 1; workers.back()->clear(); }
    while ((int)workers.size() > numThreads) workers.pop_back();
}

void Worker::iterate(const Pos &rootPos, int maxD) {
    memset(killers, 0, sizeof killers);
    for (auto &a : hist) for (auto &b : a) for (auto &x : b) x /= 2;
    for (auto &a : capHist) for (auto &b : a) for (auto &x : b) x /= 2;
    nodes = 0; bestMove = 0; score = 0; depthDone = 0;
    Pos R0 = rootPos;
    refreshAcc(0, R0);
    memcpy(keyStack, ::keyStack, sizeof(U64) * (base + 1));
    mvPiece[0] = mvPiece[1] = -1; memset(exclMove, 0, sizeof exclMove);
    int prevBest = 0, stable = 0, prevScore = 0;
    for (int d = 1; d <= maxD; d++) {
        int sd = (id == 0) ? d : min(MAXPLY - 2, d + (id & 1)); // helpers vary their depth a little
        seldepth = 0;
        int alpha = -INF, beta = INF, delta = ASP_W, s;
        if (d >= 5) { alpha = max(score - delta, -INF); beta = min(score + delta, INF); }
        for (;;) {
            s = search(R0, alpha, beta, sd, 0, true);
            if (stopFlag) break;
            if (s <= alpha) { beta = (alpha + beta) / 2; alpha = max(s - delta, -INF); }
            else if (s >= beta) beta = min(s + delta, INF);
            else break;
            delta += delta / 2;
        }
        if (stopFlag && bestMove) break;
        if (pvLen[0] > 0 && pv[0][0]) bestMove = pv[0][0];
        if (stopFlag) break;
        prevScore = d > 1 ? score : s;
        score = s; depthDone = d;
        if (id != 0) continue;
        stable = bestMove == prevBest ? stable + 1 : 0; prevBest = bestMove;
        long long ms = elapsed(); U64 n = totalNodes();
        string sc = abs(s) >= MATE_BOUND ? "mate " + to_string(s > 0 ? (MATE - s + 1) / 2 : -(MATE + s) / 2) : "cp " + to_string(s);
        printf("info depth %d seldepth %d score %s nodes %llu nps %llu", d, seldepth, sc.c_str(), (unsigned long long)n, (unsigned long long)(n * 1000 / (ms + 1)));
#ifdef SYZYGY
        if (tbHits) printf(" tbhits %llu", (unsigned long long)tbHits);
#endif
        printf(" time %lld pv", ms);
        for (int j = 0; j < pvLen[0]; j++) printf(" %s", moveStr(pv[0][j]).c_str());
        printf("\n"); fflush(stdout);
        // time: stop earlier when the best move is stable, think longer when it keeps changing or the score drops
        double scale = stable >= 4 ? 0.6 : stable >= 2 ? 0.8 : (d > 6 && stable == 0) ? 1.4 : 1.0;
        if (score < prevScore - 30) scale *= 1.3;
        if (timed && ms >= softLimit * 0.75 * scale) break;
        if (abs(s) >= MATE_BOUND && d >= 2 * (MATE - abs(s)) + 6) break; // forced mate fully seen
    }
}

Pos root; int maxDepth;
atomic<bool> holdBestmove(false); // 'go ponder' / 'go infinite': no bestmove until ponderhit or stop
long long pendSoft, pendHard; bool pendTimed;
int lastSeldepth;
#ifdef SYZYGY
// root: with few pieces left, play the tablebase (DTZ) move directly - it keeps the result and respects the 50-move rule
int tbRootMove(const Pos &p, int &score) {
    if (!tbOn || p.castle || popcnt(p.occ[2]) > (int)TB_LARGEST) return 0;
    U64 K = p.bb[KING] | p.bb[KING + 6], Q = p.bb[QUEEN] | p.bb[QUEEN + 6], R = p.bb[ROOK] | p.bb[ROOK + 6];
    U64 B = p.bb[BISHOP] | p.bb[BISHOP + 6], N = p.bb[KNIGHT] | p.bb[KNIGHT + 6], P = p.bb[PAWN] | p.bb[PAWN + 6];
    unsigned r = tb_probe_root(p.occ[WHITE], p.occ[BLACK], K, Q, R, B, N, P, p.half, 0, p.ep >= 0 ? p.ep : 0, p.side == WHITE, nullptr);
    if (r == TB_RESULT_FAILED || r == TB_RESULT_CHECKMATE || r == TB_RESULT_STALEMATE) return 0;
    int from = TB_GET_FROM(r), to = TB_GET_TO(r), pr = TB_GET_PROMOTES(r);
    static const int prMap[5] = {0, 4, 3, 2, 1}; // fathom Q,R,B,N -> engine "?nbrq" index
    MoveList ml; gen(p, ml, false);
    for (int i = 0; i < ml.n; i++) {
        int m = ml.m[i]; if (FROM(m) != from || TO(m) != to || PROMO(m) != prMap[pr]) continue;
        Pos c = p; if (!make(c, m)) continue;
        unsigned w = TB_GET_WDL(r), dtz = TB_GET_DTZ(r);
        score = w == TB_WIN ? TB_WIN_SCORE - (int)dtz : w == TB_LOSS ? -TB_WIN_SCORE + (int)dtz : w == TB_CURSED_WIN ? 1 : w == TB_BLESSED_LOSS ? -1 : 0;
        return m;
    }
    return 0;
}
#endif
void think() {
#ifdef SYZYGY
    { int sc = 0, m = tbRootMove(root, sc);
      if (m) {
          printf("info depth 1 seldepth 1 score cp %d nodes 1 nps 0 tbhits 1 time 0 pv %s\n", sc, moveStr(m).c_str()); fflush(stdout);
          while (holdBestmove) this_thread::sleep_for(chrono::milliseconds(1));
          stopFlag = true; lastBest = m; lastScore = sc; lastNodes = 1; lastDepth = 1;
          printf("bestmove %s\n", moveStr(m).c_str()); fflush(stdout); return;
      } }
#endif
    ensureWorkers();
    ttAge++;
    keyStack[base] = root.key;
    vector<thread> helpers;
    for (int i = 1; i < (int)workers.size(); i++) helpers.emplace_back([i] { workers[i]->iterate(root, MAXPLY - 2); });
    Worker &w = *workers[0];
    w.iterate(root, maxDepth);
    while (holdBestmove) this_thread::sleep_for(chrono::milliseconds(1));
    stopFlag = true;
    for (auto &h : helpers) h.join();
    int bestMove = w.bestMove;
    if (!bestMove) { MoveList ml; gen(root, ml, false); for (int i = 0; i < ml.n; i++) { Pos c = root; if (make(c, ml.m[i])) { bestMove = ml.m[i]; break; } } }
    lastBest = bestMove; lastScore = w.score; lastNodes = totalNodes(); lastDepth = w.depthDone;
    if (bestMove && w.pvLen[0] > 1 && w.pv[0][0] == bestMove) printf("bestmove %s ponder %s\n", moveStr(bestMove).c_str(), moveStr(w.pv[0][1]).c_str());
    else printf("bestmove %s\n", bestMove ? moveStr(bestMove).c_str() : "0000");
    fflush(stdout);
}

#ifdef DODO_NET
#ifdef _WIN32
#define DODO_RO_SECTION ".section .rdata,\"dr\"\n"
#else
#define DODO_RO_SECTION ".section .rodata\n"
#endif
__asm__(DODO_RO_SECTION ".global dodo_net_start\ndodo_net_start:\n.incbin \"" DODO_NET "\"\n.global dodo_net_end\ndodo_net_end:\n.byte 0\n.text\n");
extern "C" const char dodo_net_start[], dodo_net_end[];
#endif
#ifndef DODO_AUTHOR
#define DODO_AUTHOR "Dodo developers"
#endif
#ifndef DODO_VERSION
#define DODO_VERSION "1.1-dev"
#endif
void initNet() {
#ifdef DODO_NET
    if (!loadNet(dodo_net_start, dodo_net_end - dodo_net_start))
        printf("info string embedded network has the wrong size for NN_HIDDEN=%d, using hand-written eval\n", NN_HIDDEN);
#endif
}
// ---------------- UCI ----------------
thread worker;
void stopSearch() { stopFlag = true; if (worker.joinable()) worker.join(); }
int parseMove(const Pos &p, const string &s) {
    MoveList ml; gen(p, ml, false);
    for (int i = 0; i < ml.n; i++) if (moveStr(ml.m[i]) == s) { Pos c = p; if (make(c, ml.m[i])) return ml.m[i]; }
    return 0;
}
#ifndef GUI
// Fixed-position benchmark. Last line "<nodes> nodes <nps> nps" is what OpenBench parses.
static void runBench(int bd) {
    static const char *BENCH[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 1",
        "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/2P2N1P/PPB2PP1/RNBQR1K1 w - - 0 1",
        "2r3k1/pp3ppp/4p3/3pP3/3P4/P4N2/1P3PPP/2R3K1 b - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1",
        "6k1/5pp1/7p/8/3B4/1P3P2/P4KPP/2r5 b - - 0 1" };
    int savedThreads = numThreads; numThreads = 1; ensureWorkers();
    U64 total = 0; auto b0 = chrono::steady_clock::now();
    for (const char *f : BENCH) {
        setFen(root, f); base = 0; keyStack[0] = root.key;
        tt.assign(tt.size(), TTE()); clearHeuristics();
        maxDepth = bd; timed = false; nodeLimit = 0; holdBestmove = false; stopFlag = false; startT = chrono::steady_clock::now();
        think(); total += lastNodes;
    }
    long long ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - b0).count();
    printf("===========================\nDodo %s  bench depth %d\nNodes searched  : %llu\nTime (ms)       : %lld\nNodes/second    : %llu\n",
           DODO_VERSION, bd, (unsigned long long)total, ms, (unsigned long long)(total * 1000 / (ms + 1)));
    printf("%llu nodes %llu nps\n", (unsigned long long)total, (unsigned long long)(total * 1000 / (ms + 1)));
    fflush(stdout);
    numThreads = savedThreads; ensureWorkers();
}
int main(int argc, char **argv) {
    initAttacks(); initZobrist(); initEval(); initNet(); ttResize(64);
    initLmr();
    ensureWorkers();
    const string START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    setFen(root, START); base = 0; keyStack[0] = root.key;
    if (argc > 1 && string(argv[1]) == "bench") {   // "dodo bench [depth]" for OpenBench
        runBench(argc > 2 ? atoi(argv[2]) : 17);
        stopSearch();
        return 0;
    }
    string line;
    while (getline(cin, line)) {
        istringstream is(line); string tok; is >> tok;
        if (tok == "uci") {
            printf("id name Dodo " DODO_VERSION "\nid author " DODO_AUTHOR "\noption name Hash type spin default 64 min 1 max 4096\noption name Threads type spin default 1 min 1 max 256\noption name Ponder type check default false\noption name EvalFile type string default <embedded>\n"
#ifdef SYZYGY
                   "option name SyzygyPath type string default <empty>\n"
#endif
                   ); 
#ifdef TUNE
            for (auto &t : tparams()) printf("option name %s type spin default %d min %d max %d\n", t.name, *t.v, t.lo, t.hi);
#endif
            printf("uciok\n"); fflush(stdout);
        } else if (tok == "isready") { printf("readyok\n"); fflush(stdout); }
        else if (tok == "ucinewgame") { stopSearch(); ttResize((int)((tt.size() * sizeof(TTE)) >> 20)); clearHeuristics(); }
        else if (tok == "setoption") {
            string name, val, t; while (is >> t) { if (t == "name") is >> name; else if (t == "value") is >> val; }
            if (name == "Hash" && !val.empty()) { stopSearch(); ttResize(max(1, stoi(val))); }
            if (name == "EvalFile" && !val.empty()) { stopSearch(); if (val == "none") net = nullptr; else if (!loadNetFile(val)) printf("info string cannot load %s\n", val.c_str()); fflush(stdout); }
#ifdef SYZYGY
            if (name == "SyzygyPath") { stopSearch(); tb_free(); tbOn = !val.empty() && val != "<empty>" && tb_init(val.c_str()) && TB_LARGEST > 0;
                printf("info string Syzygy %s (largest %u)\n", tbOn ? "loaded" : "not loaded", (unsigned)TB_LARGEST); fflush(stdout); }
#endif
#ifdef TUNE
            for (auto &t : tparams()) if (name == t.name && !val.empty()) { *t.v = stoi(val); initLmr(); }
#endif
            if (name == "Threads" && !val.empty()) { stopSearch(); numThreads = max(1, min(256, stoi(val))); ensureWorkers(); }
        } else if (tok == "position") {
            stopSearch();
            string t, fen; is >> t;
            if (t == "startpos") { fen = START; is >> t; }
            else { while (is >> t && t != "moves") fen += t + " "; }
            setFen(root, fen); base = 0; keyStack[0] = root.key;
            if (t == "moves") while (is >> t) { int m = parseMove(root, t); if (!m) break; make(root, m); keyStack[++base] = root.key; }
        } else if (tok == "go") {
            stopSearch();
            long long wt = -1, bt = -1, wi = 0, bi = 0, mtg = 0, mt = -1; int depth = MAXPLY - 1; string t; bool isPonder = false, isInf = false;
            while (is >> t) {
                if (t == "wtime") is >> wt; else if (t == "btime") is >> bt; else if (t == "winc") is >> wi; else if (t == "binc") is >> bi;
                else if (t == "ponder") isPonder = true; else if (t == "infinite") isInf = true;
                else if (t == "movestogo") is >> mtg; else if (t == "movetime") is >> mt; else if (t == "depth") is >> depth;
                else if (t == "perft") { int d; is >> d; auto t0 = chrono::steady_clock::now(); U64 n = perft(root, d);
                    long long ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count();
                    printf("perft %d: %llu nodes, %lld ms\n", d, (unsigned long long)n, ms); fflush(stdout); depth = -1; }
            }
            if (depth < 0) continue;
            long long myT = root.side ? bt : wt, inc = root.side ? bi : wi;
            timed = false;
            if (mt > 0) { timed = true; softLimit = hardLimit = max(1LL, mt - 30); softLimit *= 2; }
            else if (myT >= 0) {
                timed = true;
                long long m = mtg ? min(mtg, 40LL) : 30;
                softLimit = myT / m + inc * 3 / 4;
                hardLimit = min(myT / 3, softLimit * 4);
                hardLimit = max(1LL, min(hardLimit, myT - 50));
                softLimit = min(softLimit, hardLimit);
            }
            holdBestmove = isPonder || isInf;
            if (isPonder) { pendTimed = timed; pendSoft = softLimit; pendHard = hardLimit; timed = false; }
            if (isInf) timed = false;
            maxDepth = depth; stopFlag = false; startT = chrono::steady_clock::now();
            worker = thread(think);
        } else if (tok == "stop") { holdBestmove = false; stopSearch(); }
        else if (tok == "ponderhit") { startT = chrono::steady_clock::now(); softLimit = pendSoft; hardLimit = pendHard; timed = pendTimed; holdBestmove = false; }
        else if (tok == "quit") { holdBestmove = false; stopSearch(); break; }
        else if (tok == "fen") {
            string f;
            for (int r = 7; r >= 0; r--) {
                int e = 0;
                for (int c = 0; c < 8; c++) {
                    int pc = root.board[r * 8 + c];
                    if (pc == NOPIECE) { e++; continue; }
                    if (e) { f += char('0' + e); e = 0; }
                    f += "PNBRQKpnbrqk"[pc];
                }
                if (e) f += char('0' + e);
                if (r) f += '/';
            }
            f += root.side ? " b " : " w ";
            string ca; if (root.castle & 1) ca += 'K'; if (root.castle & 2) ca += 'Q'; if (root.castle & 4) ca += 'k'; if (root.castle & 8) ca += 'q';
            f += ca.empty() ? "-" : ca;
            printf("fen %s %s %d 1\n", f.c_str(), root.ep >= 0 ? (string(1, 'a' + root.ep % 8) + char('1' + root.ep / 8)).c_str() : "-", root.half); fflush(stdout);
        } else if (tok == "legal") {
            MoveList ml; gen(root, ml, false);
            bool draw = root.half >= 100 || insufficient(root);
            for (int i = 0, n = 0; i <= base; i++) if (keyStack[i] == root.key) n++, draw |= n >= 3;
            printf("legal %d %d", inCheck(root) ? 1 : 0, draw ? 1 : 0);
            for (int i = 0; i < ml.n; i++) { Pos c = root; if (make(c, ml.m[i])) printf(" %s", moveStr(ml.m[i]).c_str()); }
            printf("\n"); fflush(stdout);
        }
        else if (tok == "bench") {
            stopSearch();
            int bd = 17; is >> bd;
            runBench(bd);
        }
        else if (tok == "eval") { printf("eval %d (side to move)\n", evaluate(root)); fflush(stdout); }
    }
    stopSearch();
    return 0;
}
#endif
