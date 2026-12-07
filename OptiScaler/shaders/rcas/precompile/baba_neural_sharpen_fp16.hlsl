// Neural (BaBa) sharpening — Packed FP16 (min16float4) fast path (OptiSharpen + FSR4 optimization)
//
// The network and its weights are Barbatos Bachiko's "Barbatos Neural Sharpening" 2.1 (12-Channel Neural Network 2.8),
// BaBa_Sharpen_Neural.fx + Includes/Sharpen_Neural/ModelAB_weights.fxh from BarbatosAWLS/Reshade-Shaders, MIT
// licence (see CREDITS). Weights copied verbatim from ModelAB_weights.fxh (commit 8ad93fee). Brought to OptiScaler by
// kedaitinh12 (optiscaler/OptiScaler PR #1316); later upstream work by cdozdil (flat patch subtraction, motion
// vectors per axis, the piecewise linear flat patch) and LorenzoKy (groupshared tile, alpha, motion checked on both
// axes). Our own addition: the tap limit below.
//
// The network's answer for a flat patch is subtracted (see the residual below), alpha is carried through.
//
// One compute pass instead of ReShade's two: each 16x16 group loads the luma of its 18x18 neighbourhood once into
// group shared memory, every thread runs the network on its 3x3.
//
// What the network sees (the maths follows upstream OptiScaler's merged version of this shader, plus the tap limit):
//  - The network and the aliasing and firefly limits are made for a display picture with luma in 0..1. The luma is
//    BT.601 of the colour as it is. A neighbourhood brighter than 1 is divided by its brightest tap (localScale, a
//    neighbourhood of 1 or less is not scaled), so the network always sees 0..1; nothing is compressed.
//  - SDR input in 0..1 is the original ReShade maths exactly: the result is added to Y of BT.601 YCbCr. Above 1 the
//    change is scaled by the pixel's own brightness (at most localScale), not the brightest neighbour's.
//  - HDR input (scene-linear) is gamma 2.2 encoded after the scaling. The sharpened luma is decoded again and the
//    colour is scaled by one factor (new Y / old Y), so the hue stays; near zero luma next to a large channel the
//    change is added instead, blended over a short range. There is no Reinhard curve on purpose: its inverse has a
//    pole, so a highlight would be darkened and a small change next to it would explode. Negative wide-gamut channels
//    are kept, and a neighbourhood with an Inf or NaN is passed through as it is.

// How much brighter than the pixel its neighbours may look to the network (see the tap limit in CSMain)
#ifndef BABA_TAP_LIMIT
#define BABA_TAP_LIMIT 4.0
#endif

// Optional compile-time model specialization (OptiSharpen & FSR4 zconst technique):
// compile with -D BABA_MODEL=0 (Model A) or -D BABA_MODEL=1 (Model B) to eliminate runtime branching
#ifdef BABA_MODEL
#define BABA_MODEL_SEL BABA_MODEL
#else
#define BABA_MODEL_SEL Model
#endif

#ifdef VK_MODE
cbuffer Params : register(b0, space0)
#else
cbuffer Params : register(b0)
#endif
{
    float Sharpness;    // [0, 2], 1.0 is the ReShade "Intensity" default
    float EdgeResponse; // -1 smooths edges, +1 enhances them, 0 uniform
    int Model;          // 0 Model A (standard), 1 Model B (edge-enhanced)
    int ViewMode;       // 0 normal, 1 sharpening map, 2 residual map

    int ClampOutput;
    int DynamicSharpenEnabled;
    int DisplaySizeMV;
    int Debug; // MAS debug tint

    float MotionSharpness;
    float MvScaleX;
    float MvScaleY;

    float MotionThreshold;
    float MotionScaleLimit;
    int DisplayWidth;
    int DisplayHeight;

    int MotionWidth;
    int MotionHeight;
    int HdrInput; // 1: scene-linear input, use the encoded path
    int Padding0;
};

#ifdef VK_MODE
[[vk::binding(1, 0)]]
#endif
Texture2D<float4> Source : register(t0);

#ifdef VK_MODE
[[vk::binding(2, 0)]]
#endif
Texture2D<float2> Motion : register(t1);

#ifdef VK_MODE
[[vk::binding(3, 0)]]
#endif
RWTexture2D<float4> Dest : register(u0);

// ---- Model A (ModelAB_weights.fxh, namespace ModelA)
static const min16float4 A_Local_W[27] = {
    min16float4(0.157846898, -0.124734171, -0.127510592, -0.142722160),
    min16float4(-0.081266180, -0.035668157, -0.128144190, 0.029555680),
    min16float4(0.210917711, -0.152093813, -0.240400285, 0.259769797),
    min16float4(-0.018440859, -0.024522314, -0.128880441, -0.146906286),
    min16float4(0.013216234, 0.053734783, 0.141454548, 0.003527662),
    min16float4(-0.405102581, -0.348911375, -0.129119381, 0.220478624),
    min16float4(0.160163894, 0.025609946, -0.154936627, 0.000249316),
    min16float4(0.003316377, 0.011136279, 0.057656068, -0.143218592),
    min16float4(0.270902693, 0.031090865, -0.147552043, 0.070456423),
    min16float4(-0.024166472, -0.277416319, 0.124570601, -0.051763635),
    min16float4(-0.063075431, 0.229678214, 0.024368009, 0.056972858),
    min16float4(-0.169356808, 0.238923475, -0.007092264, 0.328647912),
    min16float4(-0.493815362, 0.346248239, 0.331841409, 0.500756621),
    min16float4(-0.000619092, -0.624130189, -0.436149389, 0.508056283),
    min16float4(0.077492014, 0.104612425, -0.268455684, -0.233587697),
    min16float4(-0.042992529, -0.168081835, -0.129785717, 0.158413351),
    min16float4(0.051667836, 0.455829173, 0.141271994, -0.077929094),
    min16float4(0.113687925, 0.209046662, -0.484994620, -0.358390838),
    min16float4(0.177939489, 0.052703582, -0.057644196, -0.147503659),
    min16float4(-0.029891005, -0.118537180, 0.029043604, 0.004845856),
    min16float4(0.132930592, -0.184339643, -0.218361959, 0.174553171),
    min16float4(-0.058614843, -0.305103749, 0.254780143, -0.034503106),
    min16float4(0.153854638, 0.107778028, 0.209778413, -0.009218552),
    min16float4(-0.360170394, -0.132584587, 0.632588685, -0.138400137),
    min16float4(0.190503091, 0.291831911, -0.109605379, -0.063311636),
    min16float4(0.040927604, -0.064029731, 0.092040010, -0.070735231),
    min16float4(0.178212926, 0.068329029, -0.240759194, -0.314655423),
};
static const min16float4 A_Local_B[3] = {
    min16float4(0.013958196, -0.034602143, 0.017349342, 0.051420901),
    min16float4(-0.002181380, 0.005415063, -0.001871437, -0.040856525),
    min16float4(0.021341776, 0.016098073, -0.027485607, -0.000488010),
};
static const min16float4 A_Local_A[3] = {
    min16float4(-2.387171745, -0.272749335, -2.923240185, -0.953309059),
    min16float4(-2.168637514, 0.855447471, -0.171175957, 0.460944146),
    min16float4(0.312436283, -0.096803114, -0.173512161, -1.026450276),
};
static const min16float4 A_Mix_W[36] = {
    min16float4(-0.073890910, 0.442915738, 0.062885523, -0.237529442),
    min16float4(-0.354415715, 0.255197883, -0.292075455, -0.725630701),
    min16float4(0.864738226, -0.477833390, -0.162099168, -0.246071026),
    min16float4(-0.159830540, 0.038192000, -0.158631608, 0.733967006),
    min16float4(-0.008712847, 2.043683290, 0.222858787, -0.048534606),
    min16float4(0.136713073, 1.056981683, 0.002627724, -0.462668061),
    min16float4(-0.014323278, -1.849385142, -0.047311105, -0.018056788),
    min16float4(0.160120249, -1.340586066, -0.508502781, 0.158020362),
    min16float4(-1.483291268, -0.006965798, 0.160122022, 0.114788808),
    min16float4(-0.399437845, 0.087671049, -0.143500865, -0.267752349),
    min16float4(1.759939194, 0.065428883, -0.316779077, -0.108699806),
    min16float4(0.717141092, -0.080086760, 0.126877829, -0.354385585),
    min16float4(0.471214026, 0.549063981, -0.014970109, -0.376401037),
    min16float4(-0.918480992, -0.645617664, -0.418581784, 0.288688481),
    min16float4(-0.821215689, -0.385795057, 0.239962846, 0.137052476),
    min16float4(0.160448000, 0.688369751, 0.691993833, -0.424544305),
    min16float4(0.332775176, -0.024426594, 0.425284505, 0.222185135),
    min16float4(0.145794243, -0.145882696, -0.765440702, -0.024649546),
    min16float4(-0.084028967, -1.247046232, -0.231615975, 0.664888382),
    min16float4(0.312038898, 1.263586879, 0.364498079, 0.522409737),
    min16float4(0.051209208, 0.561254084, -0.455035418, -0.320654094),
    min16float4(0.305358291, -0.254941225, -0.346134901, -0.292018741),
    min16float4(0.262363881, -2.439566135, -0.590004444, -0.150398821),
    min16float4(-0.222656667, -0.202635348, -0.225798979, -0.067541674),
    min16float4(-1.269040704, -0.059846044, 0.084006079, 0.706222057),
    min16float4(-0.877907932, -0.114583023, 0.211630091, 0.710830331),
    min16float4(-1.432761431, -0.421258569, 0.412224859, 0.558480740),
    min16float4(-0.141609788, -0.390305877, 0.055484608, 0.364328563),
    min16float4(0.175326273, -0.270830810, -0.473862469, 0.326092124),
    min16float4(0.375253499, 0.119935840, -0.175328150, 0.249779537),
    min16float4(-0.483496517, -1.311672688, 0.200376466, -0.228427365),
    min16float4(-0.040529206, -1.643486500, -0.170545414, -0.095221654),
    min16float4(-0.319517046, -0.295663029, -0.056098495, -0.444056034),
    min16float4(-0.355080426, -0.660095990, 0.286984503, 0.303410649),
    min16float4(-0.786878586, 0.552567244, -0.875478148, 0.512069345),
    min16float4(0.965228558, -0.123915620, 0.122943603, 0.157081172),
};
static const min16float4 A_Mix_B[3] = {
    min16float4(0.031355277, 0.220565408, -0.028643996, -0.000396760),
    min16float4(0.053762030, 0.191098660, 0.028867338, -0.012472775),
    min16float4(0.009898989, -0.032807596, 0.000105271, -0.024801077),
};
static const min16float4 A_Mix_A[3] = {
    min16float4(-1.785561442, -0.498042375, -0.242182761, -1.958031893),
    min16float4(-5.690943241, -0.729003668, -0.219683945, -3.025264025),
    min16float4(-2.192382336, -1.276227236, -0.214304626, -2.779862165),
};
static const min16float4 A_Out_W[3] = {
    min16float4(-1.723722577, -1.003309250, 1.881006837, 0.553851724),
    min16float4(-0.404766232, 0.851177633, 0.785482407, -0.269340128),
    min16float4(-0.382485956, 0.502349734, -0.833594918, 1.040693045),
};
static const float A_Out_Bias = 0.041042306;

// ---- Model B (ModelAB_weights.fxh, namespace ModelB)
static const min16float4 B_Local_W[27] = {
    min16float4(-0.180299282, 0.014662747, 0.062037338, 0.162913963),
    min16float4(-0.096845955, -0.120704472, 0.018369380, 0.099958651),
    min16float4(-0.069051631, 0.084565893, 0.073071629, 0.168920413),
    min16float4(-0.040158097, -0.134107947, 0.069352902, 0.256246716),
    min16float4(-0.170313105, -0.429769307, -0.140258655, -0.072976060),
    min16float4(0.006422973, -0.032386098, 0.088514760, -0.294761181),
    min16float4(-0.186079368, 0.002835276, 0.152039975, 0.139015242),
    min16float4(-0.001664574, 0.045396138, 0.168260053, -0.068442158),
    min16float4(0.247336522, 0.189809218, -0.182572842, 0.225187257),
    min16float4(-0.070876308, 0.080869898, 0.216372654, -0.001347039),
    min16float4(0.298240304, -0.487868726, -0.011222760, 0.326351106),
    min16float4(-0.563833356, 0.083959579, -0.075837053, -0.235026225),
    min16float4(0.436923504, 0.340757638, -0.517588019, 0.083469912),
    min16float4(-0.197693869, 0.114102028, 0.453443885, -0.177208096),
    min16float4(0.035827920, -0.366167694, 0.453837216, 0.398048311),
    min16float4(-0.022785911, -0.090594806, 0.096829072, -0.151360869),
    min16float4(-0.159646124, 0.201200619, -0.038751587, 0.155050546),
    min16float4(0.400151104, -0.125081092, -0.035440426, -0.357304394),
    min16float4(0.123323008, 0.150079280, -0.071160279, -0.032094222),
    min16float4(-0.247537255, 0.395797133, -0.195361555, -0.067078769),
    min16float4(-0.094768256, 0.182795376, -0.047163446, 0.144929826),
    min16float4(0.147065058, 0.056526992, -0.022634532, -0.406054407),
    min16float4(0.090287514, -0.481248379, -0.089255974, -0.089840382),
    min16float4(-0.188313007, 0.200342402, -0.209137321, -0.289527595),
    min16float4(-0.157484218, -0.062786549, 0.087097272, -0.055152047),
    min16float4(-0.246287793, -0.003776026, -0.153421938, 0.065058291),
    min16float4(0.229671970, 0.031603150, 0.160108879, 0.226898223),
};
static const min16float4 B_Local_B[3] = {
    min16float4(0.076806329, -0.002794162, 0.061713792, -0.002923975),
    min16float4(0.026175125, -0.153714553, 0.074806444, -0.009952844),
    min16float4(-0.002780868, -0.010205056, -0.021362821, 0.022398105),
};
static const min16float4 B_Local_A[3] = {
    min16float4(-1.442547083, -1.845595598, -1.306786060, -0.781065464),
    min16float4(-0.109224759, -0.269420534, -0.060583767, 4.149562359),
    min16float4(-0.792430758, -1.190022588, 0.142513722, 0.115136072),
};
static const min16float4 B_Mix_W[36] = {
    min16float4(-0.229082733, -0.512871683, 0.736965120, -0.114540882),
    min16float4(0.480870575, 0.391051710, -0.417410672, 0.369169980),
    min16float4(0.789031744, -0.195746094, -0.737288594, -0.646142125),
    min16float4(-0.600302875, 0.046118792, 0.435882509, -0.587501466),
    min16float4(0.311843961, 0.229555234, -0.347491890, -0.145946071),
    min16float4(0.009561459, -0.459208190, 0.736723900, 0.021142924),
    min16float4(0.175059706, 0.691861987, 0.824216008, -0.017000724),
    min16float4(0.547766745, 0.373978168, -0.503097653, -0.090789184),
    min16float4(-0.323113024, 0.993536174, 0.120587423, 0.773548186),
    min16float4(0.269746661, -0.397482157, 0.399009675, 3.502569199),
    min16float4(-0.435575575, -0.646290779, 0.176628053, -3.576125145),
    min16float4(-0.345212072, 0.522237957, -0.069926046, -1.903903365),
    min16float4(-0.351149797, 0.594739795, -0.068887308, 0.360132426),
    min16float4(0.535218537, 0.025757920, -0.459538639, 0.198079765),
    min16float4(0.165266067, -0.195548356, -0.235718101, 0.526902139),
    min16float4(-0.848744035, -0.241835013, -0.068041831, -0.782595038),
    min16float4(-0.879847527, 0.880598426, -1.479037523, -0.044767305),
    min16float4(-0.176006883, -0.002988719, 0.832145870, 0.274749726),
    min16float4(-0.411046326, -0.018310603, 0.489419967, -0.265991926),
    min16float4(-0.665538311, -0.007513349, -0.313240737, -0.339458108),
    min16float4(0.112935498, -0.615179121, -0.769895375, -0.700175762),
    min16float4(-0.025276352, -0.236055046, 0.435621321, -1.177589297),
    min16float4(-0.114177100, -1.120269060, -0.591441274, -2.321050406),
    min16float4(0.182142422, -0.052835885, -0.442020327, -1.241039634),
    min16float4(-0.475019783, 0.175065041, 0.764335096, -0.890451252),
    min16float4(0.582823992, -0.069464915, -0.495929092, 0.401011854),
    min16float4(0.399218798, 0.489937872, -0.335512757, -0.769207895),
    min16float4(-0.224198133, -0.468186438, 0.389229238, 0.309193313),
    min16float4(0.180819586, -0.296335191, -0.511490107, 0.079025216),
    min16float4(0.271378279, 0.528470814, 0.503377557, 0.125316218),
    min16float4(0.378717065, 0.111551061, 0.790561855, -0.215333298),
    min16float4(-0.264145225, 0.326991796, -0.568252385, 0.097437136),
    min16float4(-0.549045265, 0.121311098, -0.427249581, 0.354185373),
    min16float4(0.272755206, -0.557049394, -0.097753078, -2.256846189),
    min16float4(-0.553730965, -0.940150917, 0.235617280, 1.546710849),
    min16float4(0.228109702, 0.454378009, -0.301024586, -3.406354189),
};
static const min16float4 B_Mix_B[3] = {
    min16float4(0.017644040, -0.120309018, -0.029212048, 0.068806812),
    min16float4(0.053569581, -0.141184986, 0.036499061, -0.027951837),
    min16float4(0.221204460, -0.030860605, 0.061900575, 0.100701667),
};
static const min16float4 B_Mix_A[3] = {
    min16float4(-1.701528668, -2.895941973, -0.477188736, -0.332290858),
    min16float4(0.147276983, -0.674965382, 0.295771748, -0.229368791),
    min16float4(-0.975452960, -3.820577860, -1.948044658, -1.310231686),
};
static const min16float4 B_Out_W[3] = {
    min16float4(-0.875323415, 1.467422843, -1.980630398, -0.803634167),
    min16float4(-1.479813099, -1.135522127, -0.968504190, 0.906366646),
    min16float4(-1.197628736, 1.004730344, 1.426059246, -2.517558813),
};
static const float B_Out_Bias = 0.065220654;

// -----------------------------------------------------------------------------
// Colour
// -----------------------------------------------------------------------------

// BT.601 luma and YCbCr, the original's (bb_colorspace.fxh), for SDR and HDR alike
float GetLuma(float3 rgb) { return dot(rgb, float3(0.299, 0.587, 0.114)); }

float3 RGBToYCbCr(float3 rgb)
{
    float y = GetLuma(rgb);
    return float3(y, (rgb.b - y) * 0.564 + 0.5, (rgb.r - y) * 0.713 + 0.5);
}

float3 YCbCrToRGB(float3 ycbcr)
{
    float cb = ycbcr.y - 0.5;
    float cr = ycbcr.z - 0.5;
    return float3(ycbcr.x + 1.403 * cr, ycbcr.x - 0.344 * cb - 0.714 * cr, ycbcr.x + 1.770 * cb);
}

// The network wants luma in 0..1: a neighbourhood brighter than 1 is scaled down by its brightest tap (a dark one
// is not scaled up). With HdrInput the input is linear, gamma 2.2 makes it perceptual.
float EncodeLuma(float l, float localScale)
{
    float n = l / localScale;
    return HdrInput > 0 ? pow(max(n, 0.0), 1.0 / 2.2) : n;
}

// HDR only, the SDR path adds the change directly
float DecodeLuma(float e, float localScale) { return pow(max(e, 0.0), 2.2) * localScale; }

// Bit test: the compiler can optimise isfinite / isnan away
bool IsFinite(float x) { return (asuint(x) & 0x7f800000) != 0x7f800000; }

// -----------------------------------------------------------------------------
// Motion adaptive sharpness (same rule as the depth aware shaders), result in [0, 2]
// -----------------------------------------------------------------------------

float ComputeAdaptiveSharpness(int2 p)
{
    float s = Sharpness;

    if (DynamicSharpenEnabled > 0)
    {
        int2 mp = DisplaySizeMV > 0 ? p : int2((float2(p) + 0.5) * (float2(MotionWidth, MotionHeight) / float2(DisplayWidth, DisplayHeight)));
        mp = clamp(mp, int2(0, 0), int2(MotionWidth - 1, MotionHeight - 1));
        float2 mv = Motion.Load(int3(mp, 0)).rg;

        float motion = max(abs(mv.x * MvScaleX), abs(mv.y * MvScaleY));
        float add = 0.0;

        if (motion > MotionThreshold)
            add = ((motion - MotionThreshold) / max(MotionScaleLimit - MotionThreshold, 1e-6)) * MotionSharpness;

        s += clamp(add, min(0.0, MotionSharpness), max(0.0, MotionSharpness));
    }

    return clamp(s, 0.0, 2.0);
}

// Reddish where motion added sharpness, greenish where it removed it
float3 ApplyMasDebugTint(float3 color, float baseSharpness, float adaptiveSharpness)
{
    color.r *= 1.0 + 12.0 * max(adaptiveSharpness - baseSharpness, 0.0);
    color.g *= 1.0 + 12.0 * max(baseSharpness - adaptiveSharpness, 0.0);
    return color;
}

// -----------------------------------------------------------------------------
// Network: 3x3 conv 1->12, PReLU, 1x1 12->12, PReLU, 1x1 12->1 (luma residual)
// taps row major (0 1 2 / 3 4 5 / 6 7 8), weights as in ModelAB_weights.fxh
// -----------------------------------------------------------------------------

// Layer 1: 3x3 convolution, 12 channels as 3 float4 groups, then PReLU
#define BABA_LAYER1(P)                                                                                                 \
    float4 L1[3] = { P##Local_B[0], P##Local_B[1], P##Local_B[2] };                                                    \
    [unroll] for (int t = 0; t < 9; t++)                                                                               \
    {                                                                                                                  \
        L1[0] += taps[t] * P##Local_W[t * 3 + 0];                                                                      \
        L1[1] += taps[t] * P##Local_W[t * 3 + 1];                                                                      \
        L1[2] += taps[t] * P##Local_W[t * 3 + 2];                                                                      \
    }

// PReLU of layer 1, then layers 2 and 3. Shared by the full and the flat patch evaluation
#define BABA_TAIL(P)                                                                                                   \
    [unroll] for (int a = 0; a < 3; a++)                                                                               \
        L1[a] = max(0.0, L1[a]) + min(0.0, L1[a]) * P##Local_A[a];                                                     \
    float4 L2[3] = { P##Mix_B[0], P##Mix_B[1], P##Mix_B[2] };                                                          \
    [unroll] for (int g = 0; g < 3; g++)                                                                               \
    {                                                                                                                  \
        [unroll] for (int i = 0; i < 3; i++)                                                                           \
        {                                                                                                              \
            L2[g].x += dot(L1[i], P##Mix_W[g * 12 + i * 4 + 0]);                                                       \
            L2[g].y += dot(L1[i], P##Mix_W[g * 12 + i * 4 + 1]);                                                       \
            L2[g].z += dot(L1[i], P##Mix_W[g * 12 + i * 4 + 2]);                                                       \
            L2[g].w += dot(L1[i], P##Mix_W[g * 12 + i * 4 + 3]);                                                       \
        }                                                                                                              \
    }                                                                                                                  \
    [unroll] for (int b = 0; b < 3; b++)                                                                               \
        L2[b] = max(0.0, L2[b]) + min(0.0, L2[b]) * P##Mix_A[b];                                                       \
    return P##Out_Bias + dot(L2[0], P##Out_W[0]) + dot(L2[1], P##Out_W[1]) + dot(L2[2], P##Out_W[2]);

float RunNetA(float (min16float)taps[9]) { BABA_LAYER1(A_) BABA_TAIL(A_) }
float RunNetB(float (min16float)taps[9]) { BABA_LAYER1(B_) BABA_TAIL(B_) }

// BEGIN GENERATED FLAT PATCH (tools/gen_baba_flat.py)
// Network answer for a flat patch (all 9 taps = mean). With one input and PReLU activations it is piecewise
// linear in mean: a base line plus a hinge at every breakpoint, the same function as RunNetA/B on a flat patch
// (float32 differs ~1e-6). Exact for any mean: the outer intervals are open ended.
// Regenerate with tools/gen_baba_flat.py if the weights change.
float RunNetFlatA(float mean)
{
    float r = -3.9019019 + 0.546646152 * (mean - -7.13224087);
    r += 0.00874072098 * max(mean - -6.13224087, 0.0);
    r += -0.161559872 * max(mean - -2.51984802, 0.0);
    r += 0.236969792 * max(mean - -0.707216964, 0.0);
    r += 0.0909796854 * max(mean - -0.431024405, 0.0);
    r += 0.986959893 * max(mean - -0.393120241, 0.0);
    r += -0.0126240685 * max(mean - -0.342916063, 0.0);
    r += -0.218456128 * max(mean - -0.288253671, 0.0);
    r += -0.00634175929 * max(mean - -0.188603808, 0.0);
    r += -1.06977892 * max(mean - -0.166516498, 0.0);
    r += 0.29133488 * max(mean - -0.134214626, 0.0);
    r += -0.127722376 * max(mean - -0.116665666, 0.0);
    r += 0.37837272 * max(mean - -0.029243185, 0.0);
    r += -0.828078986 * max(mean - -0.0286011566, 0.0);
    r += 0.131543844 * max(mean - -0.0248930743, 0.0);
    r += 0.248268477 * max(mean - -0.0182633031, 0.0);
    r += -0.32018676 * max(mean - -0.0153030933, 0.0);
    r += -0.150968174 * max(mean - 0.0142510684, 0.0);
    r += -0.0572397387 * max(mean - 0.0247515684, 0.0);
    r += 0.000115763535 * max(mean - 0.0550066773, 0.0);
    r += 0.0305009873 * max(mean - 0.0970190306, 0.0);
    r += 0.0681568495 * max(mean - 0.135350655, 0.0);
    r += -0.225701032 * max(mean - 0.16767087, 0.0);
    r += 0.138205237 * max(mean - 0.176185386, 0.0);
    r += 0.0379811556 * max(mean - 0.614819645, 0.0);
    r += 0.312393273 * max(mean - 0.87862861, 0.0);
    r += -0.325835521 * max(mean - 0.879908311, 0.0);
    r += -0.000897968797 * max(mean - 11.827825, 0.0);
    return r;
}

float RunNetFlatB(float mean)
{
    float r = -7.31707361 + 0.9881247 * (mean - -7.33907306);
    r += -0.0116653469 * max(mean - -6.33907306, 0.0);
    r += -0.106688302 * max(mean - -1.54762899, 0.0);
    r += 0.24397645 * max(mean - -0.853032169, 0.0);
    r += -0.418580678 * max(mean - -0.794003818, 0.0);
    r += 0.0136815823 * max(mean - -0.670213588, 0.0);
    r += 1.09211718 * max(mean - -0.480572785, 0.0);
    r += -0.88947729 * max(mean - -0.478424577, 0.0);
    r += 1.34960286 * max(mean - -0.409868462, 0.0);
    r += -1.11449681 * max(mean - -0.200443822, 0.0);
    r += -0.395228421 * max(mean - -0.0118680346, 0.0);
    r += -3.19110155 * max(mean - 0.00632336345, 0.0);
    r += 2.92045777 * max(mean - 0.00779963788, 0.0);
    r += -0.545743344 * max(mean - 0.0141646869, 0.0);
    r += 0.481058718 * max(mean - 0.0357847242, 0.0);
    r += -0.74665312 * max(mean - 0.0409117462, 0.0);
    r += 0.248145308 * max(mean - 0.0582469816, 0.0);
    r += -0.287864644 * max(mean - 0.0862950278, 0.0);
    r += -0.287965472 * max(mean - 0.0877899551, 0.0);
    r += 0.666144589 * max(mean - 0.0947852013, 0.0);
    r += -0.00776714227 * max(mean - 0.807396932, 0.0);
    r += -0.189051204 * max(mean - 1.0197797, 0.0);
    r += -0.0227799605 * max(mean - 1.32739829, 0.0);
    r += 0.0473390024 * max(mean - 1.772652, 0.0);
    r += -0.0386795977 * max(mean - 11.4904407, 0.0);
    return r;
}
// END GENERATED FLAT PATCH

// -----------------------------------------------------------------------------

// 16x16 threads + 1 pixel border on each side for the 3x3 taps (1.30 KB LDS)
#define GROUP_SIZE 16
#define TILE_SIZE (GROUP_SIZE + 2)
groupshared float s_babaLuma[TILE_SIZE][TILE_SIZE];

// OptiSharpen per-texel TileLuma sentinel: validates finiteness once per loaded texel instead of 9x per pixel
// Non-finite texels are stored as -1e30 so a single minTap < -1e29 check catches any Inf/NaN in the 3x3 window
float SafeTileLuma(float3 rgb)
{
    float l = GetLuma(rgb);
    return IsFinite(l) ? l : -1e30;
}

[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID, uint3 Gid : SV_GroupID, uint GI : SV_GroupIndex)
{
    // Luma of the group's area plus a 1 pixel border; borders clamped like ReShade's clamped sampler
    const int2 tileOrigin = int2(Gid.xy) * GROUP_SIZE - 1;
    const int2 maxPixel = int2(DisplayWidth - 1, DisplayHeight - 1);

    // OptiSharpen horizontal-pair cooperative load: 18x18 = 324 texels -> 162 pairs in one non-divergent pass
    if (GI < (TILE_SIZE * TILE_SIZE) / 2)
    {
        uint idx = GI * 2;
        uint ly = idx / TILE_SIZE;
        uint lx = idx - ly * TILE_SIZE;
        int2 src0 = clamp(tileOrigin + int2((int) lx, (int) ly), int2(0, 0), maxPixel);
        int2 src1 = clamp(tileOrigin + int2((int) lx + 1, (int) ly), int2(0, 0), maxPixel);
        float3 c0 = Source.Load(int3(src0, 0)).rgb;
        float3 c1 = Source.Load(int3(src1, 0)).rgb;
        s_babaLuma[ly][lx] = SafeTileLuma(c0);
        s_babaLuma[ly][lx + 1] = SafeTileLuma(c1);
    }

    GroupMemoryBarrierWithGroupSync();

    const int2 p = int2(DTid.xy);

    if (p.x > maxPixel.x || p.y > maxPixel.y)
        return;

    const float4 source = Source.Load(int3(p, 0));
    const float3 c = source.rgb;
    const float intensity = ComputeAdaptiveSharpness(p);

    // Nothing to add; the debug views still need the network
    if (intensity <= 0.0 && ViewMode == 0)
    {
        float3 passthrough = c;

        if (Debug > 0 && DynamicSharpenEnabled > 0)
            passthrough = ApplyMasDebugTint(passthrough, Sharpness, intensity);

        Dest[p] = float4(ClampOutput > 0 ? saturate(passthrough) : passthrough, source.a);
        return;
    }

    const int2 local = int2(DTid.xy) - tileOrigin;
    float taps[9];
    taps[0] = s_babaLuma[local.y - 1][local.x - 1];
    taps[1] = s_babaLuma[local.y - 1][local.x];
    taps[2] = s_babaLuma[local.y - 1][local.x + 1];
    taps[3] = s_babaLuma[local.y][local.x - 1];
    taps[4] = s_babaLuma[local.y][local.x];
    taps[5] = s_babaLuma[local.y][local.x + 1];
    taps[6] = s_babaLuma[local.y + 1][local.x - 1];
    taps[7] = s_babaLuma[local.y + 1][local.x];
    taps[8] = s_babaLuma[local.y + 1][local.x + 1];

    // Single-check non-finite guard + flat-patch early skip (OptiSharpen techniques)
    float minTap = min(min(min(taps[0], taps[1]), min(taps[2], taps[3])),
                       min(taps[4], min(min(taps[5], taps[6]), min(taps[7], taps[8]))));
    float maxTap = max(max(max(taps[0], taps[1]), max(taps[2], taps[3])),
                       max(taps[4], max(max(taps[5], taps[6]), max(taps[7], taps[8]))));

    // The pixel's own luma, and the scale that brings the neighbourhood to 0..1 (1 when it is already there)
    const float lumaLinear = taps[4];

    // An Inf or NaN sentinel (-1e30) or a completely flat 3x3 patch skips the neural network bit-exactly
    if (minTap < -1e29 || (ViewMode == 0 && (maxTap - minTap) <= 1e-6))
    {
        float3 passthrough = c;

        if (Debug > 0 && DynamicSharpenEnabled > 0)
            passthrough = ApplyMasDebugTint(passthrough, Sharpness, intensity);

        Dest[p] = float4(ClampOutput > 0 ? saturate(passthrough) : passthrough, source.a);
        return;
    }

    // A neighbour may look at most BABA_TAP_LIMIT times as bright as this pixel (or as BABA_TAP_LIMIT when the pixel
    // is below 1). Without it one highlight sets localScale for its eight neighbours, their own encoded luma is tiny
    // and the gamma decode turns an ordinary residual into a several fold change of the pixel (flat 1 next to 1000:
    // the diagonal neighbour went to 2.7 or 0.4). The limit only lowers taps above it; the pixel itself and any
    // 0..1 picture (limit 4 or more) are untouched. Our own addition, not in the original.
    const float tapCeiling = BABA_TAP_LIMIT * max(lumaLinear, 1.0);
    float localScale = 1.0;

    [unroll] for (int l = 0; l < 9; l++)
    {
        taps[l] = min(taps[l], tapCeiling);
        localScale = max(localScale, taps[l]);
    }

    [unroll] for (int e = 0; e < 9; e++)
        taps[e] = EncodeLuma(taps[e], localScale);

    // The network gives a small positive answer even on a flat patch (about +0.007 in its luma). Invisible on a
    // display picture, but it lifts dark linear values (HDR input) by a visible factor. Its answer for a flat patch
    // at the local mean is subtracted, so only the detail is sharpened.
    float mean = 0.0;

    [unroll] for (int m = 0; m < 9; m++)
        mean += taps[m];

    mean /= 9.0;

    float rawResidual;
#ifdef BABA_MODEL
    #if BABA_MODEL == 0
    rawResidual = RunNetA(taps) - RunNetFlatA(mean);
    #else
    rawResidual = RunNetB(taps) - RunNetFlatB(mean);
    #endif
#else
    [branch]
    if (BABA_MODEL_SEL == 0)
        rawResidual = RunNetA(taps) - RunNetFlatA(mean);
    else
        rawResidual = RunNetB(taps) - RunNetFlatB(mean);
#endif
    float normalizedResidual = saturate(abs(rawResidual) * 2.63); // 2.63 ~ 1/0.38

    if (ViewMode == 2)
    {
        Dest[p] = float4(normalizedResidual.xxx, source.a);
        return;
    }

    float residual = clamp(rawResidual, -0.5, 0.5) * 0.22;

    // Edge response: the original's two lerps are both 1 + EdgeResponse * normalizedResidual
    if (abs(EdgeResponse) > 0.001)
        residual *= 1.0 + EdgeResponse * normalizedResidual;

    if (ViewMode == 1)
    {
        Dest[p] = float4((0.5 + residual * intensity).xxx, source.a);
        return;
    }

    // Leave aliased edges and fireflies alone (cross neighbourhood, in the network's luma)
    const float lumaC = taps[4];
    const float maxN = max(max(taps[1], taps[7]), max(taps[5], taps[3]));
    const float minN = min(min(taps[1], taps[7]), min(taps[5], taps[3]));

    const float aliasingSignal = saturate((maxN - minN - 0.25) * 4.0);
    const float fireflySignal = saturate((max(max(0.0, lumaC - maxN), max(0.0, minN - lumaC)) - 0.1) * 6.0);
    residual *= 1.0 - saturate(aliasingSignal + fireflySignal);

    float3 outColor;

    // Nothing below goes under the input's own negative (wide gamut) values, or under 0 for the rest
    const float3 floorC = min(c, 0.0);

    if (HdrInput == 0)
    {
        // The change follows the pixel's own brightness, not the brightest neighbour's: a pixel at 1 next to a
        // highlight at 20 would get 20 times the change otherwise. Exactly the ReShade version while localScale is 1
        const float delta = residual * intensity * min(localScale, max(lumaLinear, 1.0));

        float3 ycbcr = RGBToYCbCr(c);
        ycbcr.x = max(min(lumaLinear, 0.0), lumaLinear + delta);
        outColor = max(floorC, YCbCrToRGB(ycbcr));
    }
    else
    {
        const float lumaOut = DecodeLuma(lumaC + residual * intensity, localScale);

        // Scaling rgb by the luma ratio keeps the hue. Only when luma is about 0 next to a large channel (black, or
        // wide gamut with negative scRGB channels) the ratio would explode: those get the luma change added instead,
        // blended over 0.05 - 0.1 of the largest channel so there is no step. A non negative pixel has a luma of at
        // least 0.114 times its largest channel, so they all take the ratio
        const float3 absC = abs(c);
        const float maxC = max(absC.r, max(absC.g, absC.b));
        const float ratioWeight = saturate((lumaLinear - 0.05 * maxC) / max(0.05 * maxC, 1e-6));
        const float ratio = lumaLinear > 0.05 * maxC ? lumaOut / lumaLinear : 1.0;

        // DecodeLuma(lumaC) and not lumaLinear: a negative luma is encoded as 0
        const float3 added = c + (lumaOut - DecodeLuma(lumaC, localScale));
        outColor = max(floorC, lerp(added, c * ratio, ratioWeight));
    }

    if (Debug > 0 && DynamicSharpenEnabled > 0)
        outColor = ApplyMasDebugTint(outColor, Sharpness, intensity);

    Dest[p] = float4(ClampOutput > 0 ? saturate(outColor) : outColor, source.a);
}
