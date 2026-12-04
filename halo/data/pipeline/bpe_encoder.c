/* Pure-C99 multi-threaded ByteLevel BPE encoder operating directly on PyArrow UTF-8 buffers.
 * Bit-exact parity with HuggingFace `tokenizers` ByteLevel BPE (Qwen2/Qwen3/GPT-4/Llama-3 regexes,
 * optional NFC normalizer, added tokens) with lazy compilation (~0.12s) and automatic HF fallback
 * for non-BMP, NFC-unsafe, or added-token documents. */

#define _GNU_SOURCE
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int32_t i32;
typedef int64_t i64;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint8_t u8;

enum {
    CLS_OTHER = 0,
    CLS_LETTER = 1,
    CLS_NUMBER = 2,
    CLS_SPACE = 3,
    CLS_UNSAFE = 4,
};

static const uint32_t kBmpRuns[922] = {
    0x00090023u, 0x00200003u, 0x0030004au, 0x004100c9u, 0x006100c9u, 0x00850003u, 0x00a00003u, 0x00aa0001u, 0x00b2000au, 0x00b50001u,
    0x00b90002u, 0x00ba0001u, 0x00bc0012u, 0x00c000b1u, 0x00d800f1u, 0x00f80431u, 0x017f0004u, 0x01800a09u, 0x02c60059u, 0x02e00021u,
    0x02ec0001u, 0x02ee0001u, 0x03000274u, 0x035000fcu, 0x03700019u, 0x03740004u, 0x03760009u, 0x0378000cu, 0x037a0019u, 0x037e0004u,
    0x037f0001u, 0x0380001cu, 0x03860001u, 0x03870004u, 0x03880011u, 0x038b0004u, 0x038c0001u, 0x038d0004u, 0x038e0099u, 0x03a20004u,
    0x03a30291u, 0x03f70451u, 0x04830024u, 0x048a0529u, 0x05300004u, 0x05310129u, 0x0557000cu, 0x05590001u, 0x05600141u, 0x058b000cu,
    0x0590016cu, 0x05bf0004u, 0x05c1000cu, 0x05c4000cu, 0x05c70044u, 0x05d000d1u, 0x05eb001cu, 0x05ef0019u, 0x05f50054u, 0x06100054u,
    0x06200151u, 0x064b00a4u, 0x0660004au, 0x066e0009u, 0x06700004u, 0x06710311u, 0x06d50001u, 0x06d60034u, 0x06df002cu, 0x06e50009u,
    0x06e7000cu, 0x06ea001cu, 0x06ee0009u, 0x06f0004au, 0x06fa0011u, 0x06ff0001u, 0x070e0004u, 0x07100001u, 0x07110004u, 0x071200e9u,
    0x073000e4u, 0x074d02c1u, 0x07b10001u, 0x07b2006cu, 0x07c0004au, 0x07ca0101u, 0x07eb0044u, 0x07f40009u, 0x07fa0001u, 0x07fb0014u,
    0x080000a9u, 0x0816001cu, 0x081a0001u, 0x081b0044u, 0x08240001u, 0x08250014u, 0x08280001u, 0x08290034u, 0x083f0004u, 0x084000c1u,
    0x08590024u, 0x085f0004u, 0x08600051u, 0x086b0024u, 0x087000b9u, 0x08890029u, 0x088f0004u, 0x0892006cu, 0x08a00149u, 0x08ca00bcu,
    0x08e300e4u, 0x090401a9u, 0x093c0004u, 0x093d0001u, 0x094d0004u, 0x09500001u, 0x0951001cu, 0x0958003cu, 0x09600009u, 0x0966004au,
    0x09710079u, 0x09840004u, 0x09850039u, 0x098d000cu, 0x098f0009u, 0x0991000cu, 0x099300a9u, 0x09a90004u, 0x09aa0031u, 0x09b10004u,
    0x09b20001u, 0x09b30014u, 0x09b60019u, 0x09ba0014u, 0x09bd0001u, 0x09be0004u, 0x09c5000cu, 0x09c9000cu, 0x09cd0004u, 0x09ce0001u,
    0x09cf0084u, 0x09e00009u, 0x09e4000cu, 0x09e6004au, 0x09f00009u, 0x09f4002au, 0x09fc0001u, 0x09fe0014u, 0x0a040004u, 0x0a050029u,
    0x0a0b001cu, 0x0a0f0009u, 0x0a11000cu, 0x0a1300a9u, 0x0a290004u, 0x0a2a0031u, 0x0a310004u, 0x0a320001u, 0x0a33000cu, 0x0a350001u,
    0x0a36000cu, 0x0a380009u, 0x0a3a001cu, 0x0a43001cu, 0x0a49000cu, 0x0a4d001cu, 0x0a52004cu, 0x0a5c0001u, 0x0a5d0044u, 0x0a66004au,
    0x0a720011u, 0x0a77004cu, 0x0a840004u, 0x0a850041u, 0x0a8e0004u, 0x0a8f0011u, 0x0a920004u, 0x0a9300a9u, 0x0aa90004u, 0x0aaa0031u,
    0x0ab10004u, 0x0ab20009u, 0x0ab40004u, 0x0ab50021u, 0x0aba0014u, 0x0abd0001u, 0x0ac60004u, 0x0aca0004u, 0x0acd0014u, 0x0ad00001u,
    0x0ad10074u, 0x0ae00009u, 0x0ae4000cu, 0x0ae6004au, 0x0af20034u, 0x0af90001u, 0x0b000004u, 0x0b040004u, 0x0b050039u, 0x0b0d000cu,
    0x0b0f0009u, 0x0b11000cu, 0x0b1300a9u, 0x0b290004u, 0x0b2a0031u, 0x0b310004u, 0x0b320009u, 0x0b340004u, 0x0b350021u, 0x0b3a0014u,
    0x0b3d0001u, 0x0b3e0004u, 0x0b45000cu, 0x0b49000cu, 0x0b4d003cu, 0x0b560044u, 0x0b5f0011u, 0x0b64000cu, 0x0b66004au, 0x0b710001u,
    0x0b72002au, 0x0b78004cu, 0x0b830001u, 0x0b840004u, 0x0b850029u, 0x0b8b0014u, 0x0b8e0011u, 0x0b910004u, 0x0b920019u, 0x0b960014u,
    0x0b990009u, 0x0b9b0004u, 0x0b9c0001u, 0x0b9d0004u, 0x0b9e0009u, 0x0ba00014u, 0x0ba30009u, 0x0ba50014u, 0x0ba80011u, 0x0bab0014u,
    0x0bae0059u, 0x0bba0024u, 0x0bc30014u, 0x0bc90004u, 0x0bcd0014u, 0x0bd00001u, 0x0bd100a4u, 0x0be60062u, 0x0bfb0024u, 0x0c050039u,
    0x0c0d0004u, 0x0c0e0011u, 0x0c110004u, 0x0c1200b1u, 0x0c290004u, 0x0c2a0079u, 0x0c3a0014u, 0x0c3d0001u, 0x0c450004u, 0x0c490004u,
    0x0c4d0054u, 0x0c580011u, 0x0c5b000cu, 0x0c5d0001u, 0x0c5e000cu, 0x0c600009u, 0x0c64000cu, 0x0c66004au, 0x0c700034u, 0x0c780032u,
    0x0c800001u, 0x0c850039u, 0x0c8d0004u, 0x0c8e0011u, 0x0c910004u, 0x0c9200b1u, 0x0ca90004u, 0x0caa0049u, 0x0cb40004u, 0x0cb50021u,
    0x0cba0014u, 0x0cbd0001u, 0x0cc20004u, 0x0cc50004u, 0x0cc90004u, 0x0ccd007cu, 0x0cdd0009u, 0x0cdf0004u, 0x0ce00009u, 0x0ce4000cu,
    0x0ce6004au, 0x0cf00004u, 0x0cf10009u, 0x0cf4005cu, 0x0d040041u, 0x0d0d0004u, 0x0d0e0011u, 0x0d110004u, 0x0d120141u, 0x0d3b000cu,
    0x0d3d0001u, 0x0d3e0004u, 0x0d450004u, 0x0d490004u, 0x0d4d0004u, 0x0d4e0001u, 0x0d50001cu, 0x0d540011u, 0x0d570004u, 0x0d580032u,
    0x0d5f0011u, 0x0d64000cu, 0x0d660092u, 0x0d7a0029u, 0x0d800004u, 0x0d840004u, 0x0d850089u, 0x0d970014u, 0x0d9a00b9u, 0x0db20004u,
    0x0db30041u, 0x0dbc0004u, 0x0dbd0001u, 0x0dbe000cu, 0x0dc00031u, 0x0dc70044u, 0x0dd50004u, 0x0dd70004u, 0x0ddf0034u, 0x0de6004au,
    0x0df0000cu, 0x0df5005cu, 0x0e010179u, 0x0e320009u, 0x0e380034u, 0x0e400031u, 0x0e48001cu, 0x0e50004au, 0x0e5c0124u, 0x0e810009u,
    0x0e830004u, 0x0e840001u, 0x0e850004u, 0x0e860021u, 0x0e8b0004u, 0x0e8c00b9u, 0x0ea40004u, 0x0ea50001u, 0x0ea60004u, 0x0ea70049u,
    0x0eb20009u, 0x0eb80014u, 0x0ebd0001u, 0x0ebe000cu, 0x0ec00021u, 0x0ec50004u, 0x0ec60001u, 0x0ec70024u, 0x0ecf0004u, 0x0ed0004au,
    0x0eda000cu, 0x0edc0019u, 0x0ee000fcu, 0x0f000001u, 0x0f18000cu, 0x0f20009au, 0x0f350004u, 0x0f370004u, 0x0f390004u, 0x0f400011u,
    0x0f430004u, 0x0f440019u, 0x0f480004u, 0x0f490019u, 0x0f4d0004u, 0x0f4e0019u, 0x0f520004u, 0x0f530019u, 0x0f570004u, 0x0f580019u,
    0x0f5c0004u, 0x0f5d0059u, 0x0f690004u, 0x0f6a0011u, 0x0f6d004cu, 0x0f780004u, 0x0f7a001cu, 0x0f800024u, 0x0f86000cu, 0x0f880021u,
    0x0f930004u, 0x0f980004u, 0x0f9d0004u, 0x0fa20004u, 0x0fa70004u, 0x0fac0004u, 0x0fb90004u, 0x0fbd0004u, 0x0fc60004u, 0x0fcd0004u,
    0x0fdb0124u, 0x10000151u, 0x102e0004u, 0x10370004u, 0x1039000cu, 0x103f0001u, 0x1040004au, 0x10500029u, 0x105a0019u, 0x10610001u,
    0x10650009u, 0x106e0011u, 0x10750061u, 0x108d0004u, 0x108e0001u, 0x1090004au, 0x10a00129u, 0x10c60004u, 0x10c70001u, 0x10c80024u,
    0x10cd0001u, 0x10ce000cu, 0x10d00151u, 0x10fc0019u, 0x110007fcu, 0x12000241u, 0x12490004u, 0x124a0019u, 0x124e000cu, 0x12500031u,
    0x12570004u, 0x12580001u, 0x12590004u, 0x125a0019u, 0x125e000cu, 0x12600141u, 0x12890004u, 0x128a0019u, 0x128e000cu, 0x12900101u,
    0x12b10004u, 0x12b20019u, 0x12b6000cu, 0x12b80031u, 0x12bf0004u, 0x12c00001u, 0x12c10004u, 0x12c20019u, 0x12c6000cu, 0x12c80071u,
    0x12d70004u, 0x12d801c1u, 0x13110004u, 0x13120019u, 0x1316000cu, 0x13180211u, 0x135b0024u, 0x1369009au, 0x137d0014u, 0x13800079u,
    0x139a002cu, 0x13a002a9u, 0x13f6000cu, 0x13f80029u, 0x13fe000cu, 0x14011359u, 0x166f0081u, 0x16800003u, 0x168100c9u, 0x169d0014u,
    0x16a00251u, 0x16ee0012u, 0x16f10039u, 0x16f90034u, 0x17000089u, 0x17140054u, 0x171f0091u, 0x17340004u, 0x17370044u, 0x17400089u,
    0x1754005cu, 0x17600061u, 0x176d0004u, 0x176e0011u, 0x17710004u, 0x1774005cu, 0x17800199u, 0x17d20004u, 0x17d70001u, 0x17dc0001u,
    0x17dd0014u, 0x17e0004au, 0x17ea002cu, 0x17f0004au, 0x17fa002cu, 0x1810004au, 0x181a002cu, 0x182002c1u, 0x18790034u, 0x18800021u,
    0x18870109u, 0x18a90004u, 0x18aa0001u, 0x18ab0024u, 0x18b00229u, 0x18f6004cu, 0x190000f1u, 0x191f0004u, 0x192c001cu, 0x19390034u,
    0x19410014u, 0x1946004au, 0x195000e9u, 0x196e000cu, 0x19700021u, 0x19750054u, 0x19800159u, 0x19ac001cu, 0x19b000c9u, 0x19ca002cu,
    0x19d00052u, 0x19db0014u, 0x1a0000b1u, 0x1a17000cu, 0x1a1c000cu, 0x1a2001a1u, 0x1a5f000cu, 0x1a750054u, 0x1a80004au, 0x1a8a002cu,
    0x1a90004au, 0x1a9a002cu, 0x1aa70001u, 0x1aae007cu, 0x1abf0204u, 0x1b050171u, 0x1b34000cu, 0x1b440004u, 0x1b450039u, 0x1b4d0014u,
    0x1b50004au, 0x1b6b0044u, 0x1b7f0004u, 0x1b8300e9u, 0x1baa000cu, 0x1bae0009u, 0x1bb0004au, 0x1bba0159u, 0x1be60004u, 0x1bf2004cu,
    0x1c000119u, 0x1c37001cu, 0x1c40004au, 0x1c4a0014u, 0x1c4d0011u, 0x1c50004au, 0x1c5a0119u, 0x1c800041u, 0x1c890034u, 0x1c900151u,
    0x1cbb000cu, 0x1cbd0011u, 0x1cc80054u, 0x1cd40064u, 0x1ce20034u, 0x1ce90019u, 0x1ced0004u, 0x1cee0029u, 0x1cf40004u, 0x1cf50009u,
    0x1cf8000cu, 0x1cfa0001u, 0x1cfb0024u, 0x1d0005f9u, 0x1dc001fcu, 0x1e0008a9u, 0x1f16000cu, 0x1f180029u, 0x1f1e000cu, 0x1f200129u,
    0x1f46000cu, 0x1f480029u, 0x1f4e000cu, 0x1f500039u, 0x1f580004u, 0x1f590001u, 0x1f5a0004u, 0x1f5b0001u, 0x1f5c0004u, 0x1f5d0001u,
    0x1f5e0004u, 0x1f5f0089u, 0x1f710004u, 0x1f720001u, 0x1f730004u, 0x1f740001u, 0x1f750004u, 0x1f760001u, 0x1f770004u, 0x1f780001u,
    0x1f790004u, 0x1f7a0001u, 0x1f7b0004u, 0x1f7c0001u, 0x1f7d0014u, 0x1f8001a1u, 0x1fb50004u, 0x1fb60021u, 0x1fbb0004u, 0x1fbc0001u,
    0x1fbe0004u, 0x1fc20011u, 0x1fc50004u, 0x1fc60011u, 0x1fc90004u, 0x1fca0001u, 0x1fcb0004u, 0x1fcc0001u, 0x1fd00011u, 0x1fd30014u,
    0x1fd60021u, 0x1fdb000cu, 0x1fe00011u, 0x1fe30004u, 0x1fe40031u, 0x1feb0004u, 0x1fec0001u, 0x1fee001cu, 0x1ff20011u, 0x1ff50004u,
    0x1ff60011u, 0x1ff90004u, 0x1ffa0001u, 0x1ffb0004u, 0x1ffc0001u, 0x1ffd0004u, 0x1fff0014u, 0x20020043u, 0x2028000bu, 0x202f0003u,
    0x205f0003u, 0x20650004u, 0x20700002u, 0x20710001u, 0x2072000cu, 0x2074002au, 0x207f0001u, 0x2080004au, 0x208f0004u, 0x20900061u,
    0x209d0014u, 0x20c100dcu, 0x20e10004u, 0x20e500d4u, 0x21020001u, 0x21070001u, 0x210a0049u, 0x21150001u, 0x21190021u, 0x21240001u,
    0x21260004u, 0x21280001u, 0x212a000cu, 0x212c0009u, 0x212f0051u, 0x213c0019u, 0x21450021u, 0x214e0001u, 0x21500192u, 0x21830009u,
    0x21850022u, 0x218c001cu, 0x2329000cu, 0x242700c4u, 0x244b00a4u, 0x246001dau, 0x24ea00aau, 0x277600eau, 0x2adc0004u, 0x2b74000cu,
    0x2b960004u, 0x2c000721u, 0x2ceb0019u, 0x2cef0014u, 0x2cf20009u, 0x2cf40024u, 0x2cfd0002u, 0x2d000129u, 0x2d260004u, 0x2d270001u,
    0x2d280024u, 0x2d2d0001u, 0x2d2e000cu, 0x2d3001b9u, 0x2d680034u, 0x2d6f0001u, 0x2d710074u, 0x2d8000b1u, 0x2d970044u, 0x2da00031u,
    0x2da70004u, 0x2da80031u, 0x2daf0004u, 0x2db00031u, 0x2db70004u, 0x2db80031u, 0x2dbf0004u, 0x2dc00031u, 0x2dc70004u, 0x2dc80031u,
    0x2dcf0004u, 0x2dd00031u, 0x2dd70004u, 0x2dd80031u, 0x2ddf0104u, 0x2e2f0001u, 0x2e5e010cu, 0x2e9a0004u, 0x2ef4005cu, 0x2fd600ccu,
    0x2ffc001cu, 0x30000003u, 0x30050009u, 0x30070002u, 0x30210042u, 0x302a002cu, 0x30310021u, 0x30380012u, 0x303b0009u, 0x30400004u,
    0x304102a9u, 0x3097001cu, 0x309d0011u, 0x30a102c9u, 0x30fc0019u, 0x31000024u, 0x31050151u, 0x31300004u, 0x313102e9u, 0x318f0004u,
    0x3192001au, 0x31a000f9u, 0x31e4005cu, 0x31f00079u, 0x321f0004u, 0x3220004au, 0x3248003au, 0x32510072u, 0x3280004au, 0x32b10072u,
    0x3400cdf9u, 0x4e00fff9u, 0x6e00fff9u, 0x8e00b461u, 0xa48d0014u, 0xa4c70044u, 0xa4d00169u, 0xa5000861u, 0xa6100079u, 0xa620004au,
    0xa62a0009u, 0xa62c009cu, 0xa6400171u, 0xa66f0004u, 0xa674004cu, 0xa67f00f1u, 0xa69e000cu, 0xa6a00229u, 0xa6e6004au, 0xa6f0000cu,
    0xa6f8003cu, 0xa7170041u, 0xa7220331u, 0xa78b01f9u, 0xa7cb0024u, 0xa7d00009u, 0xa7d20004u, 0xa7d30001u, 0xa7d40004u, 0xa7d50021u,
    0xa7da00bcu, 0xa7f20079u, 0xa8030011u, 0xa8060004u, 0xa8070019u, 0xa80c00b1u, 0xa82c001cu, 0xa830002au, 0xa83a002cu, 0xa8400199u,
    0xa878003cu, 0xa8820189u, 0xa8c40004u, 0xa8c6003cu, 0xa8d0004au, 0xa8da00bcu, 0xa8f20029u, 0xa8fb0001u, 0xa8fd0009u, 0xa900004au,
    0xa90a00d9u, 0xa92b0014u, 0xa93000b1u, 0xa953005cu, 0xa96000e1u, 0xa97d0014u, 0xa9840171u, 0xa9b30004u, 0xa9c00004u, 0xa9ce0004u,
    0xa9cf0001u, 0xa9d0004au, 0xa9da001cu, 0xa9e00021u, 0xa9e60049u, 0xa9f0004au, 0xa9fa0021u, 0xa9ff0004u, 0xaa000141u, 0xaa370044u,
    0xaa400011u, 0xaa440039u, 0xaa4e000cu, 0xaa50004au, 0xaa5a000cu, 0xaa6000b1u, 0xaa7a0001u, 0xaa7e0189u, 0xaab00004u, 0xaab10001u,
    0xaab20014u, 0xaab50009u, 0xaab7000cu, 0xaab90021u, 0xaabe000cu, 0xaac00001u, 0xaac10004u, 0xaac20001u, 0xaac300bcu, 0xaadb0011u,
    0xaae00051u, 0xaaf20011u, 0xaaf60054u, 0xab010029u, 0xab07000cu, 0xab090029u, 0xab0f000cu, 0xab110029u, 0xab170044u, 0xab200031u,
    0xab270004u, 0xab280031u, 0xab2f0004u, 0xab300151u, 0xab5c0069u, 0xab6c001cu, 0xab700391u, 0xabed0014u, 0xabf0004au, 0xabfa002cu,
    0xac00fff9u, 0xcc005d19u, 0xd7a4005cu, 0xd7b000b1u, 0xd7c7001cu, 0xd7cb0181u, 0xd7fc401cu, 0xf900086cu, 0xfa0e0009u, 0xfa100004u,
    0xfa110001u, 0xfa120004u, 0xfa130009u, 0xfa15004cu, 0xfa1f0001u, 0xfa200004u, 0xfa210001u, 0xfa220004u, 0xfa230009u, 0xfa25000cu,
    0xfa270011u, 0xfa2a06acu, 0xfb000031u, 0xfb07005cu, 0xfb130021u, 0xfb18003cu, 0xfb200041u, 0xfb2a0124u, 0xfb4f0311u, 0xfbc3007cu,
    0xfbd30b51u, 0xfd5001f9u, 0xfd90000cu, 0xfd9201a9u, 0xfdc80034u, 0xfdd000fcu, 0xfdf00059u, 0xfe1a00acu, 0xfe530004u, 0xfe670004u,
    0xfe6c001cu, 0xfe700021u, 0xfe750004u, 0xfe760431u, 0xfefd000cu, 0xff000004u, 0xff10004au, 0xff2100c9u, 0xff4100c9u, 0xff6602c1u,
    0xffbf0014u, 0xffc20029u, 0xffc8000cu, 0xffca0029u, 0xffd0000cu, 0xffd20029u, 0xffd8000cu, 0xffda0011u, 0xffdd0014u, 0xffe70004u,
    0xffef004cu, 0xfffe000cu,
};

static u8 g_bmp[65536];
static int16_t g_u2b[324];
static pthread_once_t g_tables_once = PTHREAD_ONCE_INIT;

static void init_global_tables(void) {
    memset(g_bmp, 0, sizeof(g_bmp));
    size_t nruns = sizeof(kBmpRuns) / sizeof(kBmpRuns[0]);
    for (size_t i = 0; i < nruns; ++i) {
        u32 e = kBmpRuns[i];
        u32 st = e >> 16;
        u32 cnt = ((e >> 3) & 0x1FFFu) + 1u;
        u8 val = (u8)(e & 7u);
        memset(g_bmp + st, val, cnt);
    }
    for (int i = 0; i < 324; ++i) g_u2b[i] = -1;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            g_u2b[b] = (int16_t)b;
        } else {
            g_u2b[extra++] = (int16_t)b;
        }
    }
}

/* --- Hash utilities --- */
static inline u64 hash_bytes(const u8 *p, size_t n) {
    u64 h = 14695981039346656037ULL;
    size_t i = 0;
    while (i + 8 <= n) {
        u64 w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 1099511628211ULL;
        i += 8;
    }
    while (i < n) {
        h ^= (u64)p[i++];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h | 1ULL;
}

static inline u64 hash_pair(u64 key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return key;
}

/* --- Persistent BPE model --- */
typedef struct {
    u64 key;       /* ((u64)(u32)left << 32) | (u32)right; UINT64_MAX = empty */
    u32 rank;
    i32 merged_id;
} MergeSlot;

typedef struct {
    u8 *data;
    size_t len;
} AddedTok;

typedef struct {
    i32 byte_to_id[256];
    MergeSlot *merges;
    size_t merge_mask;
    i32 max_digits; /* 1 for Qwen2/Qwen3/cl100k, 3 for Llama-3 */
    i32 has_non_monotonic;
    i32 num_added;
    AddedTok *added;
    u8 added_first[256];
    int single_first_byte; /* >= 0 if all added tokens share one first byte, else -1 */
} BpeModel;

static inline const MergeSlot *merge_lookup(const BpeModel *m, i32 a, i32 b) {
    u64 key = ((u64)(u32)a << 32) | (u32)b;
    size_t mask = m->merge_mask;
    size_t idx = (size_t)hash_pair(key) & mask;
    const MergeSlot *tab = m->merges;
    for (;;) {
        u64 k = tab[idx].key;
        if (k == key) return &tab[idx];
        if (k == UINT64_MAX) return NULL;
        idx = (idx + 1) & mask;
    }
}

/* --- Temporary vocab map for JSON parsing --- */
typedef struct {
    u64 hash;
    u32 off;
    u32 len;
    i32 id;
} VocabSlot;

typedef struct {
    VocabSlot *slots;
    size_t cap;
    size_t size;
    u8 *arena;
    size_t arena_len;
    size_t arena_cap;
} VocabMap;

static int vmap_init(VocabMap *vm, size_t cap) {
    memset(vm, 0, sizeof(*vm));
    vm->cap = cap;
    vm->slots = (VocabSlot *)calloc(cap, sizeof(VocabSlot));
    vm->arena_cap = 1 << 21; /* 2 MB initial */
    vm->arena = (u8 *)malloc(vm->arena_cap);
    if (!vm->slots || !vm->arena) {
        free(vm->slots); free(vm->arena);
        memset(vm, 0, sizeof(*vm));
        return -1;
    }
    return 0;
}

static void vmap_free(VocabMap *vm) {
    free(vm->slots);
    free(vm->arena);
    memset(vm, 0, sizeof(*vm));
}

static int vmap_grow(VocabMap *vm) {
    size_t ncap = vm->cap * 2;
    VocabSlot *ns = (VocabSlot *)calloc(ncap, sizeof(VocabSlot));
    if (!ns) return -1;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < vm->cap; ++i) {
        if (vm->slots[i].hash == 0) continue;
        size_t idx = (size_t)vm->slots[i].hash & mask;
        while (ns[idx].hash != 0) idx = (idx + 1) & mask;
        ns[idx] = vm->slots[i];
    }
    free(vm->slots);
    vm->slots = ns;
    vm->cap = ncap;
    return 0;
}

static int vmap_insert(VocabMap *vm, const u8 *s, size_t len, i32 id) {
    if ((vm->size + 1) * 10 >= vm->cap * 7) {
        if (vmap_grow(vm) != 0) return -1;
    }
    if (vm->arena_len + len > vm->arena_cap) {
        size_t nc = vm->arena_cap * 2;
        while (nc < vm->arena_len + len) nc *= 2;
        u8 *na = (u8 *)realloc(vm->arena, nc);
        if (!na) return -1;
        vm->arena = na;
        vm->arena_cap = nc;
    }
    u64 h = hash_bytes(s, len);
    size_t mask = vm->cap - 1;
    size_t idx = (size_t)h & mask;
    while (vm->slots[idx].hash != 0) {
        if (vm->slots[idx].hash == h && vm->slots[idx].len == len &&
            memcmp(vm->arena + vm->slots[idx].off, s, len) == 0) {
            vm->slots[idx].id = id;
            return 0;
        }
        idx = (idx + 1) & mask;
    }
    u32 off = (u32)vm->arena_len;
    memcpy(vm->arena + off, s, len);
    vm->arena_len += len;
    vm->slots[idx].hash = h;
    vm->slots[idx].off = off;
    vm->slots[idx].len = (u32)len;
    vm->slots[idx].id = id;
    vm->size++;
    return 0;
}

static i32 vmap_find(const VocabMap *vm, const u8 *s, size_t len) {
    u64 h = hash_bytes(s, len);
    size_t mask = vm->cap - 1;
    size_t idx = (size_t)h & mask;
    while (vm->slots[idx].hash != 0) {
        if (vm->slots[idx].hash == h && vm->slots[idx].len == len &&
            memcmp(vm->arena + vm->slots[idx].off, s, len) == 0) {
            return vm->slots[idx].id;
        }
        idx = (idx + 1) & mask;
    }
    return -1;
}

/* --- Minimal strict JSON reader for model.vocab and model.merges --- */
typedef struct {
    const char *p;
    const char *end;
} JsonCur;

static inline void skip_ws(JsonCur *c) {
    while (c->p < c->end) {
        u8 ch = (u8)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static int parse_hex4(const char *p, u32 *out) {
    u32 v = 0;
    for (int i = 0; i < 4; ++i) {
        u8 ch = (u8)p[i];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= (u32)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= (u32)(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= (u32)(ch - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static int append_utf8(u8 **buf, size_t *len, size_t *cap, u32 cp) {
    if (*len + 4 > *cap) {
        size_t nc = (*cap < 256) ? 256 : (*cap * 2);
        u8 *nb = (u8 *)realloc(*buf, nc);
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    u8 *d = *buf + *len;
    if (cp < 0x80) {
        d[0] = (u8)cp;
        *len += 1;
    } else if (cp < 0x800) {
        d[0] = (u8)(0xC0 | (cp >> 6));
        d[1] = (u8)(0x80 | (cp & 0x3F));
        *len += 2;
    } else if (cp < 0x10000) {
        d[0] = (u8)(0xE0 | (cp >> 12));
        d[1] = (u8)(0x80 | ((cp >> 6) & 0x3F));
        d[2] = (u8)(0x80 | (cp & 0x3F));
        *len += 3;
    } else {
        d[0] = (u8)(0xF0 | (cp >> 18));
        d[1] = (u8)(0x80 | ((cp >> 12) & 0x3F));
        d[2] = (u8)(0x80 | ((cp >> 6) & 0x3F));
        d[3] = (u8)(0x80 | (cp & 0x3F));
        *len += 4;
    }
    return 0;
}

static int read_json_string(JsonCur *c, u8 **buf, size_t *out_len, size_t *cap) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return -1;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        u8 ch = (u8)*c->p++;
        if (ch == '"') {
            *out_len = len;
            return 0;
        }
        if (ch != '\\') {
            if (len + 1 > *cap) {
                size_t nc = (*cap < 256) ? 256 : (*cap * 2);
                u8 *nb = (u8 *)realloc(*buf, nc);
                if (!nb) return -1;
                *buf = nb; *cap = nc;
            }
            (*buf)[len++] = ch;
            continue;
        }
        if (c->p >= c->end) return -1;
        u8 esc = (u8)*c->p++;
        u8 out_b = 0;
        switch (esc) {
            case '"': out_b = '"'; break;
            case '\\': out_b = '\\'; break;
            case '/': out_b = '/'; break;
            case 'b': out_b = '\b'; break;
            case 'f': out_b = '\f'; break;
            case 'n': out_b = '\n'; break;
            case 'r': out_b = '\r'; break;
            case 't': out_b = '\t'; break;
            case 'u': {
                if (c->p + 4 > c->end) return -1;
                u32 cp = 0;
                if (parse_hex4(c->p, &cp) != 0) return -1;
                c->p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && c->p + 6 <= c->end && c->p[0] == '\\' && c->p[1] == 'u') {
                    u32 lo = 0;
                    if (parse_hex4(c->p + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                        c->p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                if (append_utf8(buf, &len, cap, cp) != 0) return -1;
                continue;
            }
            default: return -1;
        }
        if (len + 1 > *cap) {
            size_t nc = (*cap < 256) ? 256 : (*cap * 2);
            u8 *nb = (u8 *)realloc(*buf, nc);
            if (!nb) return -1;
            *buf = nb; *cap = nc;
        }
        (*buf)[len++] = out_b;
    }
    return -1;
}

static int skip_json_value(JsonCur *c);

static int skip_json_string(JsonCur *c) {
    if (c->p >= c->end || *c->p != '"') return -1;
    c->p++;
    while (c->p < c->end) {
        u8 ch = (u8)*c->p++;
        if (ch == '"') return 0;
        if (ch == '\\') {
            if (c->p >= c->end) return -1;
            c->p++;
        }
    }
    return -1;
}

static int skip_json_value(JsonCur *c) {
    skip_ws(c);
    if (c->p >= c->end) return -1;
    char ch = *c->p;
    if (ch == '"') return skip_json_string(c);
    if (ch == '{') {
        c->p++;
        skip_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
        for (;;) {
            skip_ws(c);
            if (skip_json_string(c) != 0) return -1;
            skip_ws(c);
            if (c->p >= c->end || *c->p != ':') return -1;
            c->p++;
            if (skip_json_value(c) != 0) return -1;
            skip_ws(c);
            if (c->p >= c->end) return -1;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == '}') { c->p++; return 0; }
            return -1;
        }
    }
    if (ch == '[') {
        c->p++;
        skip_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return 0; }
        for (;;) {
            if (skip_json_value(c) != 0) return -1;
            skip_ws(c);
            if (c->p >= c->end) return -1;
            if (*c->p == ',') { c->p++; continue; }
            if (*c->p == ']') { c->p++; return 0; }
            return -1;
        }
    }
    while (c->p < c->end) {
        u8 b = (u8)*c->p;
        if (b == ',' || b == '}' || b == ']' || b == ' ' || b == '\t' || b == '\r' || b == '\n') break;
        c->p++;
    }
    return 0;
}

static int read_json_i64(JsonCur *c, i64 *out) {
    skip_ws(c);
    if (c->p >= c->end) return -1;
    int neg = 0;
    if (*c->p == '-') { neg = 1; c->p++; }
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return -1;
    i64 v = 0;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        v = v * 10 + (*c->p - '0');
        c->p++;
    }
    *out = neg ? -v : v;
    return 0;
}

/* Convert a ByteLevel UTF-8 token string into raw bytes. Returns raw length, or -1 if non-ByteLevel. */
static ssize_t bytelevel_utf8_to_raw(const u8 *src, size_t src_len, u8 **dst, size_t *dst_cap) {
    if (src_len > *dst_cap) {
        size_t nc = src_len < 256 ? 256 : src_len * 2;
        u8 *nb = (u8 *)realloc(*dst, nc);
        if (!nb) return -1;
        *dst = nb;
        *dst_cap = nc;
    }
    size_t i = 0, out = 0;
    while (i < src_len) {
        u8 b0 = src[i];
        u32 cp;
        if (b0 < 0x80) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < src_len && (src[i + 1] & 0xC0) == 0x80) {
            cp = ((u32)(b0 & 0x1F) << 6) | (u32)(src[i + 1] & 0x3F);
            i += 2;
        } else {
            return -1;
        }
        if (cp >= 324 || g_u2b[cp] < 0) return -1;
        (*dst)[out++] = (u8)g_u2b[cp];
    }
    return (ssize_t)out;
}

typedef struct {
    u64 key;
    i32 merged_id;
} RawMerge;

static int parse_vocab_and_merges(
    const char *json_buf,
    size_t json_len,
    i32 byte_to_id[256],
    MergeSlot **out_merges,
    size_t *out_mask,
    i32 *out_non_monotonic
) {
    JsonCur cur = {json_buf, json_buf + json_len};
    skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') return -1;
    cur.p++;

    u8 *kbuf = NULL, *sbuf = NULL, *rbuf1 = NULL, *rbuf2 = NULL, *cbuf = NULL;
    size_t kcap = 0, scap = 0, rcap1 = 0, rcap2 = 0, ccap = 0;
    size_t klen = 0, slen = 0;
    int found_model = 0;

    VocabMap vmap;
    if (vmap_init(&vmap, 1 << 18) != 0) return -1;

    RawMerge *raw_merges = NULL;
    size_t rm_len = 0, rm_cap = 0;
    int seen_bytes = 0;
    for (int i = 0; i < 256; ++i) byte_to_id[i] = -1;

    /* Find "model" in top-level JSON object */
    skip_ws(&cur);
    while (cur.p < cur.end && *cur.p != '}') {
        if (read_json_string(&cur, &kbuf, &klen, &kcap) != 0) goto fail;
        skip_ws(&cur);
        if (cur.p >= cur.end || *cur.p != ':') goto fail;
        cur.p++;
        if (klen == 5 && memcmp(kbuf, "model", 5) == 0) {
            found_model = 1;
            skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != '{') goto fail;
            cur.p++;
            const char *merges_start = NULL;
            int has_vocab = 0, has_merges = 0;
            skip_ws(&cur);
            while (cur.p < cur.end && *cur.p != '}') {
                if (read_json_string(&cur, &kbuf, &klen, &kcap) != 0) goto fail;
                skip_ws(&cur);
                if (cur.p >= cur.end || *cur.p != ':') goto fail;
                cur.p++;
                if (klen == 5 && memcmp(kbuf, "vocab", 5) == 0) {
                    has_vocab = 1;
                    skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != '{') goto fail;
                    cur.p++;
                    skip_ws(&cur);
                    while (cur.p < cur.end && *cur.p != '}') {
                        if (read_json_string(&cur, &sbuf, &slen, &scap) != 0) goto fail;
                        skip_ws(&cur);
                        if (cur.p >= cur.end || *cur.p != ':') goto fail;
                        cur.p++;
                        i64 id64 = 0;
                        if (read_json_i64(&cur, &id64) != 0 || id64 < 0 || id64 > INT32_MAX) goto fail;
                        ssize_t rlen = bytelevel_utf8_to_raw(sbuf, slen, &rbuf1, &rcap1);
                        if (rlen > 0) {
                            if (vmap_insert(&vmap, rbuf1, (size_t)rlen, (i32)id64) != 0) goto fail;
                            if (rlen == 1) {
                                if (byte_to_id[rbuf1[0]] < 0) seen_bytes++;
                                byte_to_id[rbuf1[0]] = (i32)id64;
                            }
                        }
                        skip_ws(&cur);
                        if (cur.p < cur.end && *cur.p == ',') { cur.p++; skip_ws(&cur); }
                    }
                    if (cur.p >= cur.end || *cur.p != '}') goto fail;
                    cur.p++;
                } else if (klen == 6 && memcmp(kbuf, "merges", 6) == 0) {
                    has_merges = 1;
                    skip_ws(&cur);
                    merges_start = cur.p;
                    if (skip_json_value(&cur) != 0) goto fail;
                } else {
                    if (skip_json_value(&cur) != 0) goto fail;
                }
                skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == ',') { cur.p++; skip_ws(&cur); }
            }
            if (!has_vocab || !has_merges || seen_bytes != 256) goto fail;

            /* Now parse merges using completed vmap (works even if merges appeared before vocab!) */
            JsonCur mc = {merges_start, json_buf + json_len};
            skip_ws(&mc);
            if (mc.p >= mc.end || *mc.p != '[') goto fail;
            mc.p++;
            skip_ws(&mc);
            rm_cap = 1 << 18;
            raw_merges = (RawMerge *)malloc(rm_cap * sizeof(RawMerge));
            if (!raw_merges) goto fail;

            while (mc.p < mc.end && *mc.p != ']') {
                ssize_t rl1 = -1, rl2 = -1;
                if (*mc.p == '[') {
                    mc.p++;
                    if (read_json_string(&mc, &sbuf, &slen, &scap) != 0) goto fail;
                    rl1 = bytelevel_utf8_to_raw(sbuf, slen, &rbuf1, &rcap1);
                    skip_ws(&mc);
                    if (mc.p >= mc.end || *mc.p != ',') goto fail;
                    mc.p++;
                    if (read_json_string(&mc, &sbuf, &slen, &scap) != 0) goto fail;
                    rl2 = bytelevel_utf8_to_raw(sbuf, slen, &rbuf2, &rcap2);
                    skip_ws(&mc);
                    if (mc.p >= mc.end || *mc.p != ']') goto fail;
                    mc.p++;
                } else if (*mc.p == '"') {
                    if (read_json_string(&mc, &sbuf, &slen, &scap) != 0) goto fail;
                    const u8 *sp = (const u8 *)memchr(sbuf, ' ', slen);
                    if (!sp) goto fail;
                    size_t l1 = (size_t)(sp - sbuf);
                    size_t l2 = slen - l1 - 1;
                    rl1 = bytelevel_utf8_to_raw(sbuf, l1, &rbuf1, &rcap1);
                    rl2 = bytelevel_utf8_to_raw(sp + 1, l2, &rbuf2, &rcap2);
                } else {
                    goto fail;
                }
                if (rl1 <= 0 || rl2 <= 0) goto fail;
                i32 id1 = vmap_find(&vmap, rbuf1, (size_t)rl1);
                i32 id2 = vmap_find(&vmap, rbuf2, (size_t)rl2);
                size_t clen = (size_t)rl1 + (size_t)rl2;
                if (clen > ccap) {
                    size_t nc = clen < 256 ? 256 : clen * 2;
                    u8 *nb = (u8 *)realloc(cbuf, nc);
                    if (!nb) goto fail;
                    cbuf = nb; ccap = nc;
                }
                memcpy(cbuf, rbuf1, (size_t)rl1);
                memcpy(cbuf + rl1, rbuf2, (size_t)rl2);
                i32 idm = vmap_find(&vmap, cbuf, clen);
                if (id1 < 0 || id2 < 0 || idm < 0) goto fail;

                if (rm_len == rm_cap) {
                    size_t nc = rm_cap * 2;
                    RawMerge *nm = (RawMerge *)realloc(raw_merges, nc * sizeof(RawMerge));
                    if (!nm) goto fail;
                    raw_merges = nm;
                    rm_cap = nc;
                }
                raw_merges[rm_len].key = ((u64)(u32)id1 << 32) | (u32)id2;
                raw_merges[rm_len].merged_id = idm;
                rm_len++;

                skip_ws(&mc);
                if (mc.p < mc.end && *mc.p == ',') { mc.p++; skip_ws(&mc); }
            }
            break;
        } else {
            if (skip_json_value(&cur) != 0) goto fail;
        }
        skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == ',') { cur.p++; skip_ws(&cur); }
    }
    if (!found_model) goto fail;

    /* Build flat open-addressed merge hash table (load factor <= 0.35 for minimal probing) */
    size_t mcap = 16;
    while (mcap < rm_len * 3 + 16) mcap <<= 1;
    MergeSlot *mtab = (MergeSlot *)malloc(mcap * sizeof(MergeSlot));
    if (!mtab) goto fail;
    for (size_t i = 0; i < mcap; ++i) {
        mtab[i].key = UINT64_MAX;
        mtab[i].rank = UINT32_MAX;
        mtab[i].merged_id = -1;
    }
    size_t mask = mcap - 1;
    for (size_t r = 0; r < rm_len; ++r) {
        u64 key = raw_merges[r].key;
        size_t idx = (size_t)hash_pair(key) & mask;
        while (mtab[idx].key != UINT64_MAX) {
            if (mtab[idx].key == key) goto next_merge; /* keep earliest rank on duplicate */
            idx = (idx + 1) & mask;
        }
        mtab[idx].key = key;
        mtab[idx].rank = (u32)r;
        mtab[idx].merged_id = raw_merges[r].merged_id;
    next_merge:;
    }

    *out_merges = mtab;
    *out_mask = mask;

    /* Detect non-monotonic merge ranks where a newly created token can participate in a lower-rank merge. */
    i32 non_monotonic = 0;
    i32 max_id = 0;
    for (size_t r = 0; r < rm_len; ++r) {
        i32 id1 = (i32)(raw_merges[r].key >> 32);
        i32 id2 = (i32)(raw_merges[r].key & 0xFFFFFFFFu);
        i32 mid = raw_merges[r].merged_id;
        if (id1 > max_id) max_id = id1;
        if (id2 > max_id) max_id = id2;
        if (mid > max_id) max_id = mid;
    }
    if (rm_len > 0) {
        if (max_id < 0 || max_id > (1 << 24)) {
            non_monotonic = 1;
        } else {
            i32 *max_birth = (i32 *)malloc((size_t)(max_id + 1) * sizeof(i32));
            if (!max_birth) {
                non_monotonic = 1;
            } else {
                memset(max_birth, 0xFF, (size_t)(max_id + 1) * sizeof(i32));
                for (size_t r = 0; r < rm_len; ++r) {
                    i32 mid = raw_merges[r].merged_id;
                    if ((i32)r > max_birth[mid]) max_birth[mid] = (i32)r;
                }
                for (size_t r = 0; r < rm_len; ++r) {
                    i32 id1 = (i32)(raw_merges[r].key >> 32);
                    i32 id2 = (i32)(raw_merges[r].key & 0xFFFFFFFFu);
                    if (max_birth[id1] >= (i32)r || max_birth[id2] >= (i32)r) {
                        non_monotonic = 1;
                        break;
                    }
                }
                free(max_birth);
            }
        }
    }
    *out_non_monotonic = non_monotonic;

    free(raw_merges);
    vmap_free(&vmap);
    free(kbuf); free(sbuf); free(rbuf1); free(rbuf2); free(cbuf);
    return 0;

fail:
    free(raw_merges);
    vmap_free(&vmap);
    free(kbuf); free(sbuf); free(rbuf1); free(rbuf2); free(cbuf);
    return -1;
}

void *halo_bpe_create(
    const char *json_buf,
    size_t json_len,
    i32 max_digits,
    const char *const *added_tokens,
    const i32 *added_lens,
    i32 num_added
) {
    pthread_once(&g_tables_once, init_global_tables);
    if (!json_buf || json_len == 0 || (max_digits != 1 && max_digits != 3)) return NULL;

    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;
    m->max_digits = max_digits;
    m->single_first_byte = -1;

    if (parse_vocab_and_merges(
            json_buf, json_len, m->byte_to_id, &m->merges, &m->merge_mask, &m->has_non_monotonic
        ) != 0) {
        free(m);
        return NULL;
    }

    if (num_added > 0 && added_tokens && added_lens) {
        m->added = (AddedTok *)calloc((size_t)num_added, sizeof(AddedTok));
        if (!m->added) {
            free(m->merges); free(m);
            return NULL;
        }
        int first_seen = -2;
        for (i32 i = 0; i < num_added; ++i) {
            i32 alen = added_lens[i];
            if (alen <= 0) continue;
            u8 *copy = (u8 *)malloc((size_t)alen);
            if (!copy) {
                for (i32 j = 0; j < m->num_added; ++j) free(m->added[j].data);
                free(m->added); free(m->merges); free(m);
                return NULL;
            }
            memcpy(copy, added_tokens[i], (size_t)alen);
            m->added[m->num_added].data = copy;
            m->added[m->num_added].len = (size_t)alen;
            m->num_added++;
            u8 fb = copy[0];
            m->added_first[fb] = 1;
            if (first_seen == -2) first_seen = (int)fb;
            else if (first_seen != (int)fb) first_seen = -1;
        }
        m->single_first_byte = (first_seen >= 0) ? first_seen : -1;
    }
    return m;
}

void halo_bpe_free(void *ptr) {
    BpeModel *m = (BpeModel *)ptr;
    if (!m) return;
    if (m->added) {
        for (i32 i = 0; i < m->num_added; ++i) free(m->added[i].data);
        free(m->added);
    }
    free(m->merges);
    free(m);
}

/* --- Per-thread word cache + long-word BPE heap --- */
#define WCACHE_SIZE 16384
#define WCACHE_MASK (WCACHE_SIZE - 1)
#define WCACHE_MAX_BYTES 48
#define WCACHE_MAX_TOKS 16

typedef struct {
    u64 hash;
    u8 len;
    u8 ntoks;
    u8 bytes[WCACHE_MAX_BYTES];
    i32 toks[WCACHE_MAX_TOKS];
} WordCacheSlot;

typedef struct {
    u32 rank;
    i32 pos;
    i32 merged_id;
} HeapNode;

typedef struct {
    WordCacheSlot *cache;
    i32 *out_buf;
    size_t out_len;
    size_t out_cap;
    /* Scratch for long pre-tokens (L > 256) */
    i32 *ll_id;
    i32 *ll_prev;
    i32 *ll_next;
    size_t ll_cap;
    HeapNode *heap;
    size_t heap_cap;
} ThreadCtx;

static int tctx_init(ThreadCtx *tc) {
    memset(tc, 0, sizeof(*tc));
    tc->cache = (WordCacheSlot *)calloc(WCACHE_SIZE, sizeof(WordCacheSlot));
    tc->out_cap = 1 << 18;
    tc->out_buf = (i32 *)malloc(tc->out_cap * sizeof(i32));
    if (!tc->cache || !tc->out_buf) {
        free(tc->cache); free(tc->out_buf);
        memset(tc, 0, sizeof(*tc));
        return -1;
    }
    return 0;
}

static void tctx_free(ThreadCtx *tc) {
    free(tc->cache);
    free(tc->out_buf);
    free(tc->ll_id);
    free(tc->ll_prev);
    free(tc->ll_next);
    free(tc->heap);
    memset(tc, 0, sizeof(*tc));
}

static inline int tctx_reserve(ThreadCtx *tc, size_t extra) {
    if (tc->out_len + extra <= tc->out_cap) return 0;
    size_t nc = tc->out_cap * 2;
    while (nc < tc->out_len + extra) nc *= 2;
    i32 *nb = (i32 *)realloc(tc->out_buf, nc * sizeof(i32));
    if (!nb) return -1;
    tc->out_buf = nb;
    tc->out_cap = nc;
    return 0;
}

static inline int heap_less(HeapNode a, HeapNode b) {
    return (a.rank < b.rank) || (a.rank == b.rank && a.pos < b.pos);
}

static int heap_push(ThreadCtx *tc, size_t *hsz, HeapNode v) {
    if (*hsz == tc->heap_cap) {
        size_t nc = tc->heap_cap ? tc->heap_cap * 2 : 1024;
        HeapNode *nh = (HeapNode *)realloc(tc->heap, nc * sizeof(HeapNode));
        if (!nh) return -1;
        tc->heap = nh;
        tc->heap_cap = nc;
    }
    size_t i = (*hsz)++;
    HeapNode *h = tc->heap;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!heap_less(v, h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = v;
    return 0;
}

static inline HeapNode heap_pop(HeapNode *h, size_t *hsz) {
    HeapNode top = h[0];
    size_t n = --(*hsz);
    if (n > 0) {
        HeapNode last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t best = (r < n && heap_less(h[r], h[l])) ? r : l;
            if (!heap_less(h[best], last)) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

static int encode_pretoken_long(const BpeModel *m, ThreadCtx *tc, const u8 *tok, size_t len) {
    if (len > tc->ll_cap) {
        size_t nc = len < 1024 ? 1024 : len * 2;
        i32 *ni = (i32 *)realloc(tc->ll_id, nc * sizeof(i32));
        i32 *np = (i32 *)realloc(tc->ll_prev, nc * sizeof(i32));
        i32 *nn = (i32 *)realloc(tc->ll_next, nc * sizeof(i32));
        if (!ni || !np || !nn) {
            if (ni) tc->ll_id = ni;
            if (np) tc->ll_prev = np;
            if (nn) tc->ll_next = nn;
            return -1;
        }
        tc->ll_id = ni; tc->ll_prev = np; tc->ll_next = nn;
        tc->ll_cap = nc;
    }
    i32 *id = tc->ll_id;
    i32 *prev = tc->ll_prev;
    i32 *next = tc->ll_next;
    for (size_t i = 0; i < len; ++i) {
        id[i] = m->byte_to_id[tok[i]];
        prev[i] = (i32)i - 1;
        next[i] = (i + 1 < len) ? (i32)(i + 1) : -1;
    }
    size_t hsz = 0;
    for (size_t i = 0; i + 1 < len; ++i) {
        const MergeSlot *ms = merge_lookup(m, id[i], id[i + 1]);
        if (ms) {
            HeapNode hn = {ms->rank, (i32)i, ms->merged_id};
            if (heap_push(tc, &hsz, hn) != 0) return -1;
        }
    }
    while (hsz > 0) {
        HeapNode top = heap_pop(tc->heap, &hsz);
        i32 pos = top.pos;
        if (id[pos] < 0) continue;
        i32 nxt = next[pos];
        if (nxt < 0 || id[nxt] < 0) continue;
        const MergeSlot *ms = merge_lookup(m, id[pos], id[nxt]);
        if (!ms || ms->rank != top.rank) continue;

        id[pos] = top.merged_id;
        id[nxt] = -1;
        i32 nn = next[nxt];
        next[pos] = nn;
        if (nn >= 0) prev[nn] = pos;

        i32 pp = prev[pos];
        if (pp >= 0) {
            const MergeSlot *ms_l = merge_lookup(m, id[pp], id[pos]);
            if (ms_l) {
                HeapNode hn = {ms_l->rank, pp, ms_l->merged_id};
                if (heap_push(tc, &hsz, hn) != 0) return -1;
            }
        }
        if (nn >= 0) {
            const MergeSlot *ms_r = merge_lookup(m, id[pos], id[nn]);
            if (ms_r) {
                HeapNode hn = {ms_r->rank, pos, ms_r->merged_id};
                if (heap_push(tc, &hsz, hn) != 0) return -1;
            }
        }
    }
    if (tctx_reserve(tc, len) != 0) return -1;
    for (i32 cur = 0; cur >= 0; cur = next[cur]) {
        tc->out_buf[tc->out_len++] = id[cur];
    }
    return 0;
}

static inline int encode_pretoken(const BpeModel *m, ThreadCtx *tc, const u8 *tok, size_t len) {
    if (len == 1) {
        if (tctx_reserve(tc, 1) != 0) return -1;
        tc->out_buf[tc->out_len++] = m->byte_to_id[tok[0]];
        return 0;
    }
    if (__builtin_expect(m->has_non_monotonic, 0)) {
        if (len <= WCACHE_MAX_BYTES) {
            u64 h = hash_bytes(tok, len);
            WordCacheSlot *slot = &tc->cache[h & WCACHE_MASK];
            if (slot->hash == h && slot->len == (u8)len && memcmp(slot->bytes, tok, len) == 0) {
                size_t nt = slot->ntoks;
                if (tctx_reserve(tc, nt) != 0) return -1;
                memcpy(tc->out_buf + tc->out_len, slot->toks, nt * sizeof(i32));
                tc->out_len += nt;
                return 0;
            }
            size_t before = tc->out_len;
            if (encode_pretoken_long(m, tc, tok, len) != 0) return -1;
            size_t nt = tc->out_len - before;
            if (nt <= WCACHE_MAX_TOKS) {
                slot->hash = h;
                slot->len = (u8)len;
                slot->ntoks = (u8)nt;
                memcpy(slot->bytes, tok, len);
                memcpy(slot->toks, tc->out_buf + before, nt * sizeof(i32));
            }
            return 0;
        }
        return encode_pretoken_long(m, tc, tok, len);
    }
    if (len <= WCACHE_MAX_BYTES) {
        u64 h = hash_bytes(tok, len);
        WordCacheSlot *slot = &tc->cache[h & WCACHE_MASK];
        if (slot->hash == h && slot->len == (u8)len && memcmp(slot->bytes, tok, len) == 0) {
            size_t nt = slot->ntoks;
            if (tctx_reserve(tc, nt) != 0) return -1;
            memcpy(tc->out_buf + tc->out_len, slot->toks, nt * sizeof(i32));
            tc->out_len += nt;
            return 0;
        }
        i32 ids[WCACHE_MAX_BYTES];
        size_t n = len;
        for (size_t i = 0; i < n; ++i) ids[i] = m->byte_to_id[tok[i]];
        while (n >= 2) {
            u32 best_rank = UINT32_MAX;
            i32 best_a = 0, best_b = 0, best_m = 0;
            for (size_t i = 0; i + 1 < n; ++i) {
                const MergeSlot *ms = merge_lookup(m, ids[i], ids[i + 1]);
                if (ms && ms->rank < best_rank) {
                    best_rank = ms->rank;
                    best_a = ids[i];
                    best_b = ids[i + 1];
                    best_m = ms->merged_id;
                }
            }
            if (best_rank == UINT32_MAX) break;
            size_t w = 0;
            for (size_t i = 0; i < n; ) {
                if (i + 1 < n && ids[i] == best_a && ids[i + 1] == best_b) {
                    ids[w++] = best_m;
                    i += 2;
                } else {
                    ids[w++] = ids[i++];
                }
            }
            n = w;
        }
        if (n <= WCACHE_MAX_TOKS) {
            slot->hash = h;
            slot->len = (u8)len;
            slot->ntoks = (u8)n;
            memcpy(slot->bytes, tok, len);
            memcpy(slot->toks, ids, n * sizeof(i32));
        }
        if (tctx_reserve(tc, n) != 0) return -1;
        memcpy(tc->out_buf + tc->out_len, ids, n * sizeof(i32));
        tc->out_len += n;
        return 0;
    }
    if (len <= 256) {
        i32 ids[256];
        size_t n = len;
        for (size_t i = 0; i < n; ++i) ids[i] = m->byte_to_id[tok[i]];
        while (n >= 2) {
            u32 best_rank = UINT32_MAX;
            i32 best_a = 0, best_b = 0, best_m = 0;
            for (size_t i = 0; i + 1 < n; ++i) {
                const MergeSlot *ms = merge_lookup(m, ids[i], ids[i + 1]);
                if (ms && ms->rank < best_rank) {
                    best_rank = ms->rank;
                    best_a = ids[i];
                    best_b = ids[i + 1];
                    best_m = ms->merged_id;
                }
            }
            if (best_rank == UINT32_MAX) break;
            size_t w = 0;
            for (size_t i = 0; i < n; ) {
                if (i + 1 < n && ids[i] == best_a && ids[i + 1] == best_b) {
                    ids[w++] = best_m;
                    i += 2;
                } else {
                    ids[w++] = ids[i++];
                }
            }
            n = w;
        }
        if (tctx_reserve(tc, n) != 0) return -1;
        memcpy(tc->out_buf + tc->out_len, ids, n * sizeof(i32));
        tc->out_len += n;
        return 0;
    }
    return encode_pretoken_long(m, tc, tok, len);
}

/* --- Fast added-token scan --- */
static inline int contains_added_token(const BpeModel *m, const u8 *s, size_t len) {
    if (m->num_added == 0) return 0;
    if (m->single_first_byte >= 0) {
        int fb = m->single_first_byte;
        const u8 *p = s;
        const u8 *end = s + len;
        while (p < end) {
            p = (const u8 *)memchr(p, fb, (size_t)(end - p));
            if (!p) return 0;
            size_t rem = (size_t)(end - p);
            for (i32 i = 0; i < m->num_added; ++i) {
                size_t al = m->added[i].len;
                if (al <= rem && (al == 1 || p[1] == m->added[i].data[1]) && memcmp(p, m->added[i].data, al) == 0) {
                    return 1;
                }
            }
            p++;
        }
        return 0;
    }
    for (size_t pos = 0; pos < len; ++pos) {
        if (m->added_first[s[pos]]) {
            size_t rem = len - pos;
            for (i32 i = 0; i < m->num_added; ++i) {
                size_t al = m->added[i].len;
                if (al <= rem && s[pos] == m->added[i].data[0] && memcmp(s + pos, m->added[i].data, al) == 0) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* --- Exact UTF-8 codepoint decode + BMP class lookup --- */
static inline int decode_safe_cp(const u8 *s, size_t len, size_t pos, u32 *out_cp, size_t *out_clen, u8 *out_cls) {
    u8 b0 = s[pos];
    if (b0 < 0x80) {
        *out_cp = b0;
        *out_clen = 1;
        *out_cls = g_bmp[b0];
        return 1;
    }
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        if (pos + 1 >= len) return 0;
        u8 b1 = s[pos + 1];
        if ((b1 & 0xC0) != 0x80) return 0;
        u32 cp = ((u32)(b0 & 0x1F) << 6) | (u32)(b1 & 0x3F);
        u8 cls = g_bmp[cp];
        if (cls == CLS_UNSAFE) return 0;
        *out_cp = cp;
        *out_clen = 2;
        *out_cls = cls;
        return 1;
    }
    if (b0 >= 0xE0 && b0 <= 0xEF) {
        if (pos + 2 >= len) return 0;
        u8 b1 = s[pos + 1];
        u8 b2 = s[pos + 2];
        if (((b1 & 0xC0) != 0x80) || ((b2 & 0xC0) != 0x80)) return 0;
        if (b0 == 0xE0 && b1 < 0xA0) return 0;
        if (b0 == 0xED && b1 >= 0xA0) return 0;
        u32 cp = ((u32)(b0 & 0x0F) << 12) | ((u32)(b1 & 0x3F) << 6) | (u32)(b2 & 0x3F);
        u8 cls = g_bmp[cp];
        if (cls == CLS_UNSAFE) return 0;
        *out_cp = cp;
        *out_clen = 3;
        *out_cls = cls;
        return 1;
    }
    return 0; /* 4-byte non-BMP or invalid UTF-8 -> fallback */
}

/* Encode one document. Returns:
 *   >= 0 : number of tokens emitted into tc->out_buf (after truncate & eos)
 *   -1   : empty/dropped row
 *   -2   : needs HF fallback (tc->out_len rewound)
 *   -3   : OOM error */
static i32 encode_one_doc(
    const BpeModel *m,
    ThreadCtx *tc,
    const u8 *s,
    size_t len,
    i32 eos_id,
    i32 truncate_cap
) {
    if (len == 0) return -1;
    if (contains_added_token(m, s, len)) return -2;

    size_t mark = tc->out_len;
    i32 max_digits = m->max_digits;
    size_t pos = 0;

    while (pos < len) {
        u32 cp0 = 0;
        size_t clen0 = 0;
        u8 cls0 = 0;
        if (!decode_safe_cp(s, len, pos, &cp0, &clen0, &cls0)) {
            tc->out_len = mark;
            return -2;
        }

        size_t tok_end = 0;

        /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if (cp0 == '\'') {
            if (pos + 1 < len) {
                u8 b1 = s[pos + 1];
                if (b1 < 0x80) {
                    u8 l1 = (u8)(b1 | 0x20);
                    if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') {
                        tok_end = pos + 2;
                    } else if (pos + 2 < len && s[pos + 2] < 0x80) {
                        u8 l2 = (u8)(s[pos + 2] | 0x20);
                        if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) {
                            tok_end = pos + 3;
                        }
                    }
                }
            }
        }

        /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (tok_end == 0) {
            if (cls0 == CLS_LETTER) {
                size_t q = pos + clen0;
                while (q < len) {
                    u32 cpn; size_t cln; u8 clsn;
                    if (!decode_safe_cp(s, len, q, &cpn, &cln, &clsn)) { tc->out_len = mark; return -2; }
                    if (clsn != CLS_LETTER) break;
                    q += cln;
                }
                tok_end = q;
            } else if (cp0 != '\r' && cp0 != '\n' && cls0 != CLS_NUMBER && pos + clen0 < len) {
                u32 cp1; size_t cl1; u8 cls1;
                if (!decode_safe_cp(s, len, pos + clen0, &cp1, &cl1, &cls1)) { tc->out_len = mark; return -2; }
                if (cls1 == CLS_LETTER) {
                    size_t q = pos + clen0 + cl1;
                    while (q < len) {
                        u32 cpn; size_t cln; u8 clsn;
                        if (!decode_safe_cp(s, len, q, &cpn, &cln, &clsn)) { tc->out_len = mark; return -2; }
                        if (clsn != CLS_LETTER) break;
                        q += cln;
                    }
                    tok_end = q;
                }
            }
        }

        /* Branch 3: \p{N} (or \p{N}{1,3}) */
        if (tok_end == 0 && cls0 == CLS_NUMBER) {
            size_t q = pos + clen0;
            i32 cnt = 1;
            while (cnt < max_digits && q < len) {
                u32 cpn; size_t cln; u8 clsn;
                if (!decode_safe_cp(s, len, q, &cpn, &cln, &clsn)) { tc->out_len = mark; return -2; }
                if (clsn != CLS_NUMBER) break;
                q += cln;
                cnt++;
            }
            tok_end = q;
        }

        /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
        if (tok_end == 0) {
            size_t start_other = 0;
            if (cls0 == CLS_OTHER) {
                start_other = pos + clen0;
            } else if (cp0 == ' ' && pos + 1 < len) {
                u32 cp1; size_t cl1; u8 cls1;
                if (!decode_safe_cp(s, len, pos + 1, &cp1, &cl1, &cls1)) { tc->out_len = mark; return -2; }
                if (cls1 == CLS_OTHER) {
                    start_other = pos + 1 + cl1;
                }
            }
            if (start_other > 0) {
                size_t q = start_other;
                while (q < len) {
                    u32 cpn; size_t cln; u8 clsn;
                    if (!decode_safe_cp(s, len, q, &cpn, &cln, &clsn)) { tc->out_len = mark; return -2; }
                    if (clsn != CLS_OTHER) break;
                    q += cln;
                }
                while (q < len && (s[q] == '\r' || s[q] == '\n')) q++;
                tok_end = q;
            }
        }

        /* Branches 5, 6, 7: cls0 == CLS_SPACE */
        if (tok_end == 0) {
            size_t q = pos + clen0;
            size_t last_rn_end = (cp0 == '\r' || cp0 == '\n') ? q : 0;
            size_t last_ws_start = pos;
            size_t ws_count = 1;
            while (q < len) {
                u32 cpn; size_t cln; u8 clsn;
                if (!decode_safe_cp(s, len, q, &cpn, &cln, &clsn)) { tc->out_len = mark; return -2; }
                if (clsn != CLS_SPACE) break;
                last_ws_start = q;
                q += cln;
                ws_count++;
                if (cpn == '\r' || cpn == '\n') last_rn_end = q;
            }
            if (last_rn_end > 0) {
                /* Branch 5: \s*[\r\n]+ */
                tok_end = last_rn_end;
            } else if (q == len) {
                /* Branch 6: \s+(?!\S) at end of string */
                tok_end = q;
            } else if (ws_count >= 2) {
                /* Branch 6: \s+(?!\S) before \S backtracks 1 whitespace codepoint */
                tok_end = last_ws_start;
            } else {
                /* Branch 7: \s+ */
                tok_end = q;
            }
        }

        if (encode_pretoken(m, tc, s + pos, tok_end - pos) != 0) {
            tc->out_len = mark;
            return -3;
        }
        pos = tok_end;
    }

    size_t ntoks = tc->out_len - mark;
    if (truncate_cap >= 0 && ntoks > (size_t)truncate_cap) {
        ntoks = (size_t)truncate_cap;
        tc->out_len = mark + ntoks;
    }
    if (eos_id >= 0) {
        if (tctx_reserve(tc, 1) != 0) {
            tc->out_len = mark;
            return -3;
        }
        tc->out_buf[tc->out_len++] = eos_id;
        ntoks++;
    }
    if (ntoks == 0) {
        tc->out_len = mark;
        return -1;
    }
    if (ntoks > (size_t)INT32_MAX) {
        tc->out_len = mark;
        return -3;
    }
    return (i32)ntoks;
}

/* --- Multi-threaded Arrow encoding job --- */
static inline int is_valid_bit(const u8 *bitmap, i64 bit_off, i64 i) {
    if (!bitmap) return 1;
    u64 idx = (u64)(bit_off + i);
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1u) != 0;
}

static inline i64 read_off_val(const void *off_ptr, int off_is_i64, i64 i) {
    return off_is_i64 ? ((const i64 *)off_ptr)[i] : (i64)((const i32 *)off_ptr)[i];
}

typedef struct {
    const BpeModel *model;
    const void *off_ptr;
    int off_is_i64;
    const u8 *data_ptr;
    const u8 *vmap_ptr;
    i64 vmap_off;
    const void *idx_ptr;
    int idx_is_i64;
    i64 row_count;
    i32 eos_id;
    i32 truncate_cap;
    int num_threads;
    i64 *shard_starts;  /* length num_threads + 1 */
    ThreadCtx *tctxs;
    i32 *row_status;    /* >=0 token count, -1 dropped, -2 fallback */
    i64 *fallback_rows;
    i64 num_fallback;
    i32 err;
} BpeEncodeJob;

typedef struct {
    BpeEncodeJob *job;
    int tid;
} EncodeWorkerArg;

static void *encode_worker(void *arg) {
    EncodeWorkerArg *wa = (EncodeWorkerArg *)arg;
    BpeEncodeJob *job = wa->job;
    int tid = wa->tid;
    ThreadCtx *tc = &job->tctxs[tid];
    if (tctx_init(tc) != 0) {
        __atomic_store_n(&job->err, -3, __ATOMIC_RELAXED);
        return NULL;
    }
    i64 r0 = job->shard_starts[tid];
    i64 r1 = job->shard_starts[tid + 1];

    for (i64 r = r0; r < r1; ++r) {
        i64 src_r = r;
        if (job->idx_ptr) {
            src_r = job->idx_is_i64 ? ((const i64 *)job->idx_ptr)[r] : (i64)((const i32 *)job->idx_ptr)[r];
        }
        if (!is_valid_bit(job->vmap_ptr, job->vmap_off, src_r)) {
            job->row_status[r] = -1;
            continue;
        }
        i64 o0 = read_off_val(job->off_ptr, job->off_is_i64, src_r);
        i64 o1 = read_off_val(job->off_ptr, job->off_is_i64, src_r + 1);
        if (o1 <= o0) {
            job->row_status[r] = -1;
            continue;
        }
        i32 st = encode_one_doc(job->model, tc, job->data_ptr + o0, (size_t)(o1 - o0), job->eos_id, job->truncate_cap);
        if (st == -3) {
            __atomic_store_n(&job->err, -3, __ATOMIC_RELAXED);
            return NULL;
        }
        job->row_status[r] = st;
    }
    return NULL;
}

typedef struct {
    void *job_ptr;
    i64 num_fallback;
    i64 *fallback_rows;
    i32 status;
} BpeEncodeHandle;

i32 halo_bpe_encode_arrow(
    void *model_ptr,
    const void *off_ptr,
    i32 off_is_i64,
    const void *data_ptr,
    const void *vmap_ptr,
    i64 vmap_off,
    const void *idx_ptr,
    i32 idx_is_i64,
    i64 row_count,
    i32 eos_id,
    i32 truncate_cap,
    i32 num_threads,
    BpeEncodeHandle *out_handle
) {
    memset(out_handle, 0, sizeof(*out_handle));
    if (!model_ptr || row_count < 0) return -2;
    if (row_count > 0 && !off_ptr) return -2;

    int P = num_threads > 0 ? num_threads : 1;
    if ((i64)P > row_count) P = row_count > 0 ? (int)row_count : 1;

    BpeEncodeJob *job = (BpeEncodeJob *)calloc(1, sizeof(BpeEncodeJob));
    if (!job) return -4;
    job->model = (const BpeModel *)model_ptr;
    job->off_ptr = off_ptr;
    job->off_is_i64 = off_is_i64;
    job->data_ptr = (const u8 *)data_ptr;
    job->vmap_ptr = (const u8 *)vmap_ptr;
    job->vmap_off = vmap_off;
    job->idx_ptr = idx_ptr;
    job->idx_is_i64 = idx_is_i64;
    job->row_count = row_count;
    job->eos_id = eos_id;
    job->truncate_cap = truncate_cap;
    job->num_threads = P;

    job->shard_starts = (i64 *)calloc((size_t)(P + 1), sizeof(i64));
    job->tctxs = (ThreadCtx *)calloc((size_t)P, sizeof(ThreadCtx));
    job->row_status = (i32 *)malloc((size_t)(row_count > 0 ? row_count : 1) * sizeof(i32));
    if (!job->shard_starts || !job->tctxs || !job->row_status) {
        free(job->shard_starts); free(job->tctxs); free(job->row_status); free(job);
        return -4;
    }

    /* Balance shards by byte volume so long documents never create tail stragglers. */
    job->shard_starts[0] = 0;
    job->shard_starts[P] = row_count;
    if (P > 1 && row_count > 0) {
        u64 total_bytes = 0;
        if (!idx_ptr) {
            i64 b0 = read_off_val(off_ptr, off_is_i64, 0);
            i64 bN = read_off_val(off_ptr, off_is_i64, row_count);
            total_bytes = (bN > b0) ? (u64)(bN - b0) : 0;
            for (int t = 1; t < P; ++t) {
                i64 target = b0 + (i64)((total_bytes * (u64)t) / (u64)P);
                i64 lo = job->shard_starts[t - 1], hi = row_count;
                while (lo < hi) {
                    i64 mid = lo + ((hi - lo) >> 1);
                    if (read_off_val(off_ptr, off_is_i64, mid) < target) lo = mid + 1;
                    else hi = mid;
                }
                job->shard_starts[t] = lo;
            }
        } else {
            for (int t = 1; t < P; ++t) {
                job->shard_starts[t] = (row_count * t) / P;
            }
        }
    }

    if (P <= 1) {
        EncodeWorkerArg wa = {job, 0};
        encode_worker(&wa);
    } else {
        pthread_t *threads = (pthread_t *)malloc((size_t)(P - 1) * sizeof(pthread_t));
        EncodeWorkerArg *args = (EncodeWorkerArg *)malloc((size_t)P * sizeof(EncodeWorkerArg));
        u8 *launched = (u8 *)calloc((size_t)P, sizeof(u8));
        if (!threads || !args || !launched) {
            free(threads); free(args); free(launched);
            for (int t = 0; t < P; ++t) tctx_free(&job->tctxs[t]);
            free(job->shard_starts); free(job->tctxs); free(job->row_status); free(job);
            return -4;
        }
        for (int t = 0; t < P; ++t) { args[t].job = job; args[t].tid = t; }
        for (int t = 1; t < P; ++t) {
            if (pthread_create(&threads[t - 1], NULL, encode_worker, &args[t]) == 0) {
                launched[t] = 1;
            }
        }
        encode_worker(&args[0]);
        for (int t = 1; t < P; ++t) {
            if (!launched[t]) encode_worker(&args[t]);
        }
        for (int t = 1; t < P; ++t) {
            if (launched[t]) pthread_join(threads[t - 1], NULL);
        }
        free(threads);
        free(args);
        free(launched);
    }

    if (job->err != 0) {
        for (int t = 0; t < P; ++t) tctx_free(&job->tctxs[t]);
        free(job->shard_starts); free(job->tctxs); free(job->row_status); free(job);
        return -4;
    }

    i64 nfb = 0;
    for (i64 r = 0; r < row_count; ++r) {
        if (job->row_status[r] == -2) nfb++;
    }
    if (nfb > 0) {
        job->fallback_rows = (i64 *)malloc((size_t)nfb * sizeof(i64));
        if (!job->fallback_rows) {
            for (int t = 0; t < P; ++t) tctx_free(&job->tctxs[t]);
            free(job->shard_starts); free(job->tctxs); free(job->row_status); free(job);
            return -4;
        }
        i64 k = 0;
        for (i64 r = 0; r < row_count; ++r) {
            if (job->row_status[r] == -2) job->fallback_rows[k++] = r;
        }
        job->num_fallback = nfb;
    }

    out_handle->job_ptr = job;
    out_handle->num_fallback = nfb;
    out_handle->fallback_rows = job->fallback_rows;
    out_handle->status = 0;
    return 0;
}

typedef struct {
    i32 num_chunks;
    i64 total_rows;
    i64 *chunk_rows;
    i64 *chunk_tokens;
    void **chunk_offsets;
    void **chunk_values;
    i32 status;
} BpeFinalizeResult;

typedef struct {
    BpeEncodeJob *job;
    const i32 *fb_vals;
    const i32 *fb_lens;
    const i64 *fb_val_offs;
    const i64 *row_chunk;
    const i64 *row_dst_off;
    i32 **chunk_offs;
    i32 **chunk_vals;
    const i64 *row_out_idx;
    const i64 *shard_fb_start;
    int tid;
} CopyWorkerArg;

static void *copy_worker(void *arg) {
    CopyWorkerArg *wa = (CopyWorkerArg *)arg;
    BpeEncodeJob *job = wa->job;
    int tid = wa->tid;
    i64 r0 = job->shard_starts[tid];
    i64 r1 = job->shard_starts[tid + 1];
    const i32 *tbuf = job->tctxs[tid].out_buf;
    size_t tpos = 0;
    i64 fbi = wa->shard_fb_start[tid];

    for (i64 r = r0; r < r1; ++r) {
        i32 st = job->row_status[r];
        if (st == -1) continue;
        i64 ch = wa->row_chunk[r];
        if (st == -2) {
            i32 flen = wa->fb_lens[fbi];
            i64 foff = wa->fb_val_offs[fbi];
            fbi++;
            if (flen <= 0) continue;
            i64 d = wa->row_dst_off[r];
            i64 oidx = wa->row_out_idx[r];
            wa->chunk_offs[ch][oidx] = (i32)d;
            memcpy(wa->chunk_vals[ch] + d, wa->fb_vals + foff, (size_t)flen * sizeof(i32));
        } else {
            i64 d = wa->row_dst_off[r];
            i64 oidx = wa->row_out_idx[r];
            wa->chunk_offs[ch][oidx] = (i32)d;
            memcpy(wa->chunk_vals[ch] + d, tbuf + tpos, (size_t)st * sizeof(i32));
            tpos += (size_t)st;
        }
    }
    return NULL;
}

void halo_bpe_job_free(void *job_ptr) {
    BpeEncodeJob *job = (BpeEncodeJob *)job_ptr;
    if (!job) return;
    for (int t = 0; t < job->num_threads; ++t) tctx_free(&job->tctxs[t]);
    free(job->shard_starts);
    free(job->tctxs);
    free(job->row_status);
    free(job->fallback_rows);
    free(job);
}

void halo_bpe_free_buffer(void *ptr) {
    free(ptr);
}

i32 halo_bpe_finalize_arrow(
    void *job_ptr,
    const i32 *fb_vals,
    const i32 *fb_lens,
    i64 max_chunk_tokens,
    BpeFinalizeResult *out_res
) {
    memset(out_res, 0, sizeof(*out_res));
    BpeEncodeJob *job = (BpeEncodeJob *)job_ptr;
    if (!job || max_chunk_tokens < 1) return -2;

    i64 N = job->row_count;
    int P = job->num_threads;
    i64 nfb = job->num_fallback;

    i64 *fb_val_offs = NULL;
    if (nfb > 0) {
        fb_val_offs = (i64 *)malloc((size_t)(nfb + 1) * sizeof(i64));
        if (!fb_val_offs) { halo_bpe_job_free(job); return -4; }
        i64 acc = 0;
        for (i64 i = 0; i < nfb; ++i) {
            fb_val_offs[i] = acc;
            if (fb_lens[i] > 0) acc += fb_lens[i];
        }
        fb_val_offs[nfb] = acc;
    }

    i64 *row_chunk = (i64 *)malloc((size_t)(N > 0 ? N : 1) * sizeof(i64));
    i64 *row_dst_off = (i64 *)malloc((size_t)(N > 0 ? N : 1) * sizeof(i64));
    i64 *row_out_idx = (i64 *)malloc((size_t)(N > 0 ? N : 1) * sizeof(i64));
    i64 *shard_fb_start = (i64 *)calloc((size_t)(P + 1), sizeof(i64));
    if (!row_chunk || !row_dst_off || !row_out_idx || !shard_fb_start) {
        free(fb_val_offs); free(row_chunk); free(row_dst_off); free(row_out_idx); free(shard_fb_start);
        halo_bpe_job_free(job);
        return -4;
    }

    /* Pass 1: assign each kept row to a chunk (keeping each chunk <= max_chunk_tokens <= INT32_MAX). */
    size_t ccap = 16;
    i64 *c_rows = (i64 *)calloc(ccap, sizeof(i64));
    i64 *c_toks = (i64 *)calloc(ccap, sizeof(i64));
    if (!c_rows || !c_toks) {
        free(fb_val_offs); free(row_chunk); free(row_dst_off); free(row_out_idx); free(shard_fb_start);
        free(c_rows); free(c_toks);
        halo_bpe_job_free(job);
        return -4;
    }

    i32 cur_c = 0;
    i64 cur_r = 0, cur_t = 0, total_rows = 0;
    i64 fbi = 0;
    int cur_shard = 0;
    for (i64 r = 0; r < N; ++r) {
        while (cur_shard < P && r == job->shard_starts[cur_shard]) {
            shard_fb_start[cur_shard] = fbi;
            cur_shard++;
        }
        i32 st = job->row_status[r];
        i32 rlen = 0;
        if (st == -1) continue;
        if (st == -2) {
            rlen = fb_lens[fbi++];
            if (rlen <= 0) continue;
        } else {
            rlen = st;
        }
        if (cur_r > 0 && cur_t + rlen > max_chunk_tokens) {
            c_rows[cur_c] = cur_r;
            c_toks[cur_c] = cur_t;
            cur_c++;
            if ((size_t)cur_c >= ccap) {
                size_t nc = ccap * 2;
                i64 *nr = (i64 *)realloc(c_rows, nc * sizeof(i64));
                i64 *nt = (i64 *)realloc(c_toks, nc * sizeof(i64));
                if (!nr || !nt) {
                    free(nr ? nr : c_rows); free(nt ? nt : c_toks);
                    free(fb_val_offs); free(row_chunk); free(row_dst_off); free(row_out_idx); free(shard_fb_start);
                    halo_bpe_job_free(job);
                    return -4;
                }
                c_rows = nr; c_toks = nt; ccap = nc;
            }
            cur_r = 0;
            cur_t = 0;
        }
        row_chunk[r] = cur_c;
        row_out_idx[r] = cur_r;
        row_dst_off[r] = cur_t;
        cur_r++;
        cur_t += rlen;
        total_rows++;
    }
    while (cur_shard <= P) shard_fb_start[cur_shard++] = fbi;

    i32 num_chunks = 0;
    if (total_rows > 0) {
        c_rows[cur_c] = cur_r;
        c_toks[cur_c] = cur_t;
        num_chunks = cur_c + 1;
    }

    out_res->num_chunks = num_chunks;
    out_res->total_rows = total_rows;
    if (num_chunks == 0) {
        free(c_rows); free(c_toks);
        free(fb_val_offs); free(row_chunk); free(row_dst_off); free(row_out_idx); free(shard_fb_start);
        halo_bpe_job_free(job);
        return 0;
    }

    out_res->chunk_rows = c_rows;
    out_res->chunk_tokens = c_toks;
    out_res->chunk_offsets = (void **)calloc((size_t)num_chunks, sizeof(void *));
    out_res->chunk_values = (void **)calloc((size_t)num_chunks, sizeof(void *));
    i32 **co_typed = (i32 **)malloc((size_t)num_chunks * sizeof(i32 *));
    i32 **cv_typed = (i32 **)malloc((size_t)num_chunks * sizeof(i32 *));
    if (!out_res->chunk_offsets || !out_res->chunk_values || !co_typed || !cv_typed) goto oom;

    for (i32 c = 0; c < num_chunks; ++c) {
        co_typed[c] = (i32 *)malloc((size_t)(c_rows[c] + 1) * sizeof(i32));
        cv_typed[c] = (i32 *)malloc((size_t)(c_toks[c] > 0 ? c_toks[c] : 1) * sizeof(i32));
        if (!co_typed[c] || !cv_typed[c]) goto oom;
        co_typed[c][c_rows[c]] = (i32)c_toks[c];
        out_res->chunk_offsets[c] = co_typed[c];
        out_res->chunk_values[c] = cv_typed[c];
    }

    if (P <= 1) {
        CopyWorkerArg wa = {job, fb_vals, fb_lens, fb_val_offs, row_chunk, row_dst_off, co_typed, cv_typed, row_out_idx, shard_fb_start, 0};
        copy_worker(&wa);
    } else {
        pthread_t *threads = (pthread_t *)malloc((size_t)(P - 1) * sizeof(pthread_t));
        CopyWorkerArg *args = (CopyWorkerArg *)malloc((size_t)P * sizeof(CopyWorkerArg));
        u8 *launched = (u8 *)calloc((size_t)P, sizeof(u8));
        if (!threads || !args || !launched) {
            free(threads); free(args); free(launched);
            goto oom;
        }
        for (int t = 0; t < P; ++t) {
            args[t].job = job;
            args[t].fb_vals = fb_vals;
            args[t].fb_lens = fb_lens;
            args[t].fb_val_offs = fb_val_offs;
            args[t].row_chunk = row_chunk;
            args[t].row_dst_off = row_dst_off;
            args[t].chunk_offs = co_typed;
            args[t].chunk_vals = cv_typed;
            args[t].row_out_idx = row_out_idx;
            args[t].shard_fb_start = shard_fb_start;
            args[t].tid = t;
        }
        for (int t = 1; t < P; ++t) {
            if (pthread_create(&threads[t - 1], NULL, copy_worker, &args[t]) == 0) {
                launched[t] = 1;
            }
        }
        copy_worker(&args[0]);
        for (int t = 1; t < P; ++t) {
            if (!launched[t]) copy_worker(&args[t]);
        }
        for (int t = 1; t < P; ++t) {
            if (launched[t]) pthread_join(threads[t - 1], NULL);
        }
        free(threads);
        free(args);
        free(launched);
    }

    free(co_typed); free(cv_typed);
    free(fb_val_offs); free(row_chunk); free(row_dst_off); free(row_out_idx); free(shard_fb_start);
    halo_bpe_job_free(job);
    return 0;

oom:
    if (out_res->chunk_offsets) {
        for (i32 c = 0; c < num_chunks; ++c) free(out_res->chunk_offsets[c]);
        free(out_res->chunk_offsets);
    }
    if (out_res->chunk_values) {
        for (i32 c = 0; c < num_chunks; ++c) free(out_res->chunk_values[c]);
        free(out_res->chunk_values);
    }
    free(c_rows); free(c_toks);
    free(co_typed); free(cv_typed);
    free(fb_val_offs); free(row_chunk); free(row_dst_off); free(row_out_idx); free(shard_fb_start);
    halo_bpe_job_free(job);
    memset(out_res, 0, sizeof(*out_res));
    return -4;
}
