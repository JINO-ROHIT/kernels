	.amdgcn_target "amdgpu9.42-amd-amdhsa-unknown-gfx942"
	.amdhsa_code_object_version 5
	.text
	.globl	v3_lds_swizzling                ; -- Begin function v3_lds_swizzling
	.p2align	8
	.type	v3_lds_swizzling,@function
v3_lds_swizzling:                       ; @v3_lds_swizzling
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.3:
	.file	1 "/root" "05_lds_padding_swizzle.py"
	.loc	1 10 0 prologue_end             ; 05_lds_padding_swizzle.py:10:0
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_branch .LBB0_0
	.loc	1 0 0 is_stmt 0                 ; :0:0
.Ltmp0:
	.p2align	8
; %bb.4:
.LBB0_0:                                ; %.lr.ph
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
.Ltmp1:
	.file	2 "/root/.venvs/triton-amd/lib/python3.12/site-packages/triton/language" "standard.py"
	.loc	2 43 13 is_stmt 1               ; standard.py:43:13 @[ 05_lds_padding_swizzle.py:29:17 ]
	s_add_i32 s0, s15, 0x7f
	.loc	2 43 12 is_stmt 0               ; standard.py:43:12 @[ 05_lds_padding_swizzle.py:29:17 ]
	s_ashr_i32 s1, s0, 31
	s_lshr_b32 s1, s1, 25
	s_add_i32 s0, s0, s1
	s_ashr_i32 s6, s0, 7
.Ltmp2:
	.loc	1 31 13 is_stmt 1               ; 05_lds_padding_swizzle.py:31:13
	s_abs_i32 s7, s6
	v_cvt_f32_u32_e32 v1, s7
	s_sub_i32 s18, 0, s7
	s_load_dwordx4 s[0:3], s[4:5], 0x20
	s_abs_i32 s5, s16
	v_rcp_f32_e32 v1, v1
	v_and_b32_e32 v2, 0x3ff, v0
	s_xor_b32 s4, s16, s6
	.loc	1 100 15                        ; 05_lds_padding_swizzle.py:100:15
	v_readfirstlane_b32 s34, v2
	.loc	1 31 13                         ; 05_lds_padding_swizzle.py:31:13
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	s_lshr_b32 s17, s34, 6
	s_bfe_u32 s19, s34, 0x20006
	.loc	1 31 13                         ; 05_lds_padding_swizzle.py:31:13
	s_ashr_i32 s4, s4, 31
	v_readfirstlane_b32 s20, v1
	s_mul_i32 s18, s18, s20
	s_mul_hi_u32 s18, s20, s18
	s_add_i32 s20, s20, s18
	s_mul_hi_u32 s18, s5, s20
	s_mul_i32 s20, s18, s7
	s_sub_i32 s5, s5, s20
	s_add_i32 s20, s18, 1
	s_sub_i32 s21, s5, s7
	s_cmp_ge_u32 s5, s7
	s_cselect_b32 s18, s20, s18
	s_cselect_b32 s5, s21, s5
	s_add_i32 s20, s18, 1
	s_cmp_ge_u32 s5, s7
	s_cselect_b32 s5, s20, s18
	s_xor_b32 s5, s5, s4
	.loc	1 58 15                         ; 05_lds_padding_swizzle.py:58:15
	v_and_b32_e32 v1, 63, v0
	.loc	1 31 13                         ; 05_lds_padding_swizzle.py:31:13
	s_sub_i32 s4, s5, s4
	.loc	1 58 15                         ; 05_lds_padding_swizzle.py:58:15
	v_lshl_or_b32 v3, s19, 6, v1
	.loc	1 32 13                         ; 05_lds_padding_swizzle.py:32:13
	s_mul_i32 s5, s4, s6
	.loc	1 58 15                         ; 05_lds_padding_swizzle.py:58:15
	v_lshrrev_b32_e32 v4, 4, v3
	.loc	1 59 15                         ; 05_lds_padding_swizzle.py:59:15
	v_and_b32_e32 v96, 15, v0
	.loc	1 32 13                         ; 05_lds_padding_swizzle.py:32:13
	s_sub_i32 s5, s16, s5
	.loc	1 58 15                         ; 05_lds_padding_swizzle.py:58:15
	v_or_b32_e32 v5, 16, v4
	v_or_b32_e32 v6, 32, v4
	v_or_b32_e32 v7, 48, v4
	v_or_b32_e32 v8, 64, v4
	v_or_b32_e32 v9, 0x50, v4
	v_or_b32_e32 v10, 0x60, v4
	v_or_b32_e32 v11, 0x70, v4
	.loc	1 59 15                         ; 05_lds_padding_swizzle.py:59:15
	v_lshlrev_b32_e32 v2, 1, v96
	.loc	1 64 22                         ; 05_lds_padding_swizzle.py:64:22
	s_lshl_b32 s18, s4, 7
	.loc	1 65 22                         ; 05_lds_padding_swizzle.py:65:22
	s_lshl_b32 s16, s5, 7
	.loc	1 67 17                         ; 05_lds_padding_swizzle.py:67:17
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[64:65], s[4:5], v4, s1, v[2:3]
	v_mad_u64_u32 v[66:67], s[4:5], v5, s1, v[2:3]
	v_mad_u64_u32 v[68:69], s[4:5], v6, s1, v[2:3]
	v_mad_u64_u32 v[70:71], s[4:5], v7, s1, v[2:3]
	v_mad_u64_u32 v[72:73], s[4:5], v8, s1, v[2:3]
	v_mad_u64_u32 v[74:75], s[4:5], v9, s1, v[2:3]
	v_mad_u64_u32 v[76:77], s[4:5], v10, s1, v[2:3]
	v_mad_u64_u32 v[78:79], s[4:5], v11, s1, v[2:3]
	.loc	1 68 17                         ; 05_lds_padding_swizzle.py:68:17
	v_mad_u64_u32 v[80:81], s[4:5], v4, s2, v[2:3]
	v_mad_u64_u32 v[82:83], s[4:5], v5, s2, v[2:3]
	v_mad_u64_u32 v[84:85], s[4:5], v6, s2, v[2:3]
	v_mad_u64_u32 v[86:87], s[4:5], v7, s2, v[2:3]
	v_mad_u64_u32 v[88:89], s[4:5], v8, s2, v[2:3]
	v_mad_u64_u32 v[90:91], s[4:5], v9, s2, v[2:3]
	v_mad_u64_u32 v[92:93], s[4:5], v10, s2, v[2:3]
	v_mad_u64_u32 v[94:95], s[4:5], v11, s2, v[2:3]
	.loc	1 65 22                         ; 05_lds_padding_swizzle.py:65:22
	s_mul_i32 s4, s16, s2
.Ltmp3:
	.loc	2 43 13                         ; standard.py:43:13 @[ 05_lds_padding_swizzle.py:79:16 ]
	s_add_i32 s0, s0, 31
.Ltmp4:
	.loc	1 65 14                         ; 05_lds_padding_swizzle.py:65:14
	s_ashr_i32 s5, s4, 31
	v_lshrrev_b32_e32 v65, 2, v3
.Ltmp5:
	.loc	2 43 12                         ; standard.py:43:12 @[ 05_lds_padding_swizzle.py:79:16 ]
	s_lshr_b32 s0, s0, 5
.Ltmp6:
	.loc	1 65 14                         ; 05_lds_padding_swizzle.py:65:14
	s_lshl_b64 s[4:5], s[4:5], 1
	v_lshlrev_b32_e32 v2, 1, v3
	v_and_b32_e32 v4, 24, v65
	s_add_u32 s2, s10, s4
	.loc	1 64 22                         ; 05_lds_padding_swizzle.py:64:22
	s_mul_i32 s4, s18, s1
	v_xor_b32_e32 v4, v4, v2
	.loc	1 65 14                         ; 05_lds_padding_swizzle.py:65:14
	s_addc_u32 s10, s11, s5
	.loc	1 64 14                         ; 05_lds_padding_swizzle.py:64:14
	s_ashr_i32 s5, s4, 31
	v_sub_u32_e32 v2, v4, v2
	s_lshl_b64 s[4:5], s[4:5], 1
	v_ashrrev_i32_e32 v2, 1, v2
	s_add_u32 s1, s8, s4
	v_add_u32_e32 v1, v2, v1
	v_lshlrev_b32_e32 v2, 6, v96
	v_lshlrev_b32_e32 v3, 3, v3
	v_and_b32_e32 v4, 48, v0
	s_movk_i32 s4, 0x430
	v_lshlrev_b32_e32 v0, 3, v0
	s_addc_u32 s8, s9, s5
	v_and_or_b32 v3, v3, s4, v2
	s_lshl_b32 s4, s34, 4
	v_and_or_b32 v0, v0, 48, v2
	s_and_b32 s4, s4, 0x400
	v_xor_b32_e32 v0, v0, v4
	s_lshl_b32 s9, s19, 8
	v_lshlrev_b32_e32 v67, 2, v1
	v_xor_b32_e32 v3, v3, v4
	v_mov_b32_e32 v60, 0
	v_add_u32_e32 v71, s4, v0
	v_lshrrev_b64 v[0:1], v1, exec
	s_add_i32 s11, s9, 0x400
	s_add_i32 s19, s9, 0x800
	s_add_i32 s20, s9, 0xc00
	s_add_i32 s21, s9, 0x1000
	s_add_i32 s22, s9, 0x1400
	s_add_i32 s23, s9, 0x1800
	s_add_i32 s24, s9, 0x1c00
	s_add_i32 s25, s9, 0x2000
	s_add_i32 s26, s9, 0x2400
	s_add_i32 s27, s9, 0x2800
	s_add_i32 s28, s9, 0x2c00
	s_add_i32 s29, s9, 0x3000
	s_add_i32 s30, s9, 0x3400
	s_add_i32 s31, s9, 0x3800
	s_add_i32 s33, s9, 0x3c00
	s_mov_b32 s7, 0x27000
	s_mov_b32 s6, 0x7ffffffe
	v_add_u32_e32 v69, 0, v3
	v_and_b32_e32 v73, 1, v0
	v_mov_b32_e32 v61, v60
	v_mov_b32_e32 v62, v60
	v_mov_b32_e32 v63, v60
	v_mov_b32_e32 v56, v60
	v_mov_b32_e32 v57, v60
	v_mov_b32_e32 v58, v60
	v_mov_b32_e32 v59, v60
	v_mov_b32_e32 v52, v60
	v_mov_b32_e32 v53, v60
	v_mov_b32_e32 v54, v60
	v_mov_b32_e32 v55, v60
	v_mov_b32_e32 v48, v60
	v_mov_b32_e32 v49, v60
	v_mov_b32_e32 v50, v60
	v_mov_b32_e32 v51, v60
	v_mov_b32_e32 v44, v60
	v_mov_b32_e32 v45, v60
	v_mov_b32_e32 v46, v60
	v_mov_b32_e32 v47, v60
	v_mov_b32_e32 v40, v60
	v_mov_b32_e32 v41, v60
	v_mov_b32_e32 v42, v60
	v_mov_b32_e32 v43, v60
	v_mov_b32_e32 v36, v60
	v_mov_b32_e32 v37, v60
	v_mov_b32_e32 v38, v60
	v_mov_b32_e32 v39, v60
	v_mov_b32_e32 v32, v60
	v_mov_b32_e32 v33, v60
	v_mov_b32_e32 v34, v60
	v_mov_b32_e32 v35, v60
	v_mov_b32_e32 v16, v60
	v_mov_b32_e32 v17, v60
	v_mov_b32_e32 v18, v60
	v_mov_b32_e32 v19, v60
	v_mov_b32_e32 v20, v60
	v_mov_b32_e32 v21, v60
	v_mov_b32_e32 v22, v60
	v_mov_b32_e32 v23, v60
	v_mov_b32_e32 v24, v60
	v_mov_b32_e32 v25, v60
	v_mov_b32_e32 v26, v60
	v_mov_b32_e32 v27, v60
	v_mov_b32_e32 v28, v60
	v_mov_b32_e32 v29, v60
	v_mov_b32_e32 v30, v60
	v_mov_b32_e32 v31, v60
	v_mov_b32_e32 v12, v60
	v_mov_b32_e32 v13, v60
	v_mov_b32_e32 v14, v60
	v_mov_b32_e32 v15, v60
	v_mov_b32_e32 v8, v60
	v_mov_b32_e32 v9, v60
	v_mov_b32_e32 v10, v60
	v_mov_b32_e32 v11, v60
	v_mov_b32_e32 v4, v60
	v_mov_b32_e32 v5, v60
	v_mov_b32_e32 v6, v60
	v_mov_b32_e32 v7, v60
	v_mov_b32_e32 v0, v60
	v_mov_b32_e32 v1, v60
	v_mov_b32_e32 v2, v60
	v_mov_b32_e32 v3, v60
	v_bfrev_b32_e32 v75, 1
.LBB0_1:                                ; =>This Inner Loop Header: Depth=1
	.loc	1 83 9                          ; 05_lds_padding_swizzle.py:83:9
	ds_bpermute_b32 v77, v67, v64
	v_cmp_eq_u32_e32 vcc, 1, v73
	s_mov_b32 m0, s9
	s_and_b32 s5, s8, 0xffff
	s_mov_b32 s4, s1
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	s_barrier
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v66
	s_mov_b32 m0, s11
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v68
	s_mov_b32 m0, s19
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v70
	s_mov_b32 m0, s20
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v72
	s_mov_b32 m0, s21
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v74
	s_mov_b32 m0, s22
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v76
	s_mov_b32 m0, s23
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v78
	s_mov_b32 m0, s24
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	.loc	1 84 9                          ; 05_lds_padding_swizzle.py:84:9
	ds_bpermute_b32 v77, v67, v80
	s_and_b32 s5, s10, 0xffff
	s_mov_b32 s4, s2
	s_mov_b32 m0, s25
	.loc	1 92 9                          ; 05_lds_padding_swizzle.py:92:9
	s_add_u32 s1, s1, 64
	.loc	1 84 9                          ; 05_lds_padding_swizzle.py:84:9
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v82
	s_mov_b32 m0, s26
	.loc	1 92 9                          ; 05_lds_padding_swizzle.py:92:9
	s_addc_u32 s8, s8, 0
	.loc	1 93 9                          ; 05_lds_padding_swizzle.py:93:9
	s_add_u32 s2, s2, 64
	s_addc_u32 s10, s10, 0
	.loc	1 84 9                          ; 05_lds_padding_swizzle.py:84:9
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v84
	s_mov_b32 m0, s27
	.loc	1 82 5                          ; 05_lds_padding_swizzle.py:82:5
	s_add_i32 s0, s0, -1
	s_cmp_lg_u32 s0, 0
	.loc	1 84 9                          ; 05_lds_padding_swizzle.py:84:9
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v86
	s_mov_b32 m0, s28
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v88
	s_mov_b32 m0, s29
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v90
	s_mov_b32 m0, s30
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v92
	s_mov_b32 m0, s31
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	ds_bpermute_b32 v77, v67, v94
	s_mov_b32 m0, s33
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_e32 v77, 1, v77
	v_cndmask_b32_e32 v77, v75, v77, vcc
	buffer_load_dword v77, s[4:7], 0 offen lds
	; asyncmark
	; wait_asyncmark(0)
	.loc	1 86 9                          ; 05_lds_padding_swizzle.py:86:9
	s_waitcnt vmcnt(0)
	s_barrier
	.loc	1 88 13                         ; 05_lds_padding_swizzle.py:88:13
	ds_read_b128 v[106:109], v71 offset:10240
	.loc	1 87 13                         ; 05_lds_padding_swizzle.py:87:13
	ds_read_b128 v[126:129], v69 offset:6144
	.loc	1 88 13                         ; 05_lds_padding_swizzle.py:88:13
	ds_read_b128 v[110:113], v71 offset:12288
	ds_read_b128 v[114:117], v71 offset:14336
	ds_read_b128 v[98:101], v71 offset:8192
	.loc	1 87 13                         ; 05_lds_padding_swizzle.py:87:13
	ds_read_b128 v[102:105], v69
	ds_read_b128 v[118:121], v69 offset:2048
	ds_read_b128 v[122:125], v69 offset:4096
	.loc	1 90 15                         ; 05_lds_padding_swizzle.py:90:15
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x16_f16 v[60:63], v[98:99], v[102:103], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[106:107], v[102:103], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[110:111], v[102:103], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[114:115], v[102:103], v[48:51]
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x16_f16 v[44:47], v[98:99], v[118:119], v[44:47]
	v_mfma_f32_16x16x16_f16 v[40:43], v[106:107], v[118:119], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[110:111], v[118:119], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[114:115], v[118:119], v[32:35]
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x16_f16 v[16:19], v[98:99], v[122:123], v[16:19]
	v_mfma_f32_16x16x16_f16 v[20:23], v[106:107], v[122:123], v[20:23]
	v_mfma_f32_16x16x16_f16 v[24:27], v[110:111], v[122:123], v[24:27]
	v_mfma_f32_16x16x16_f16 v[28:31], v[114:115], v[122:123], v[28:31]
	v_mfma_f32_16x16x16_f16 v[12:15], v[98:99], v[126:127], v[12:15]
	v_mfma_f32_16x16x16_f16 v[8:11], v[106:107], v[126:127], v[8:11]
	v_mfma_f32_16x16x16_f16 v[4:7], v[110:111], v[126:127], v[4:7]
	v_mfma_f32_16x16x16_f16 v[0:3], v[114:115], v[126:127], v[0:3]
	v_mfma_f32_16x16x16_f16 v[60:63], v[100:101], v[104:105], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[108:109], v[104:105], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[112:113], v[104:105], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[116:117], v[104:105], v[48:51]
	v_mfma_f32_16x16x16_f16 v[44:47], v[100:101], v[120:121], v[44:47]
	v_mfma_f32_16x16x16_f16 v[40:43], v[108:109], v[120:121], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[112:113], v[120:121], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[116:117], v[120:121], v[32:35]
	v_mfma_f32_16x16x16_f16 v[16:19], v[100:101], v[124:125], v[16:19]
	v_mfma_f32_16x16x16_f16 v[20:23], v[108:109], v[124:125], v[20:23]
	v_mfma_f32_16x16x16_f16 v[24:27], v[112:113], v[124:125], v[24:27]
	v_mfma_f32_16x16x16_f16 v[28:31], v[116:117], v[124:125], v[28:31]
	v_mfma_f32_16x16x16_f16 v[12:15], v[100:101], v[128:129], v[12:15]
	v_mfma_f32_16x16x16_f16 v[8:11], v[108:109], v[128:129], v[8:11]
	v_mfma_f32_16x16x16_f16 v[4:7], v[112:113], v[128:129], v[4:7]
	v_mfma_f32_16x16x16_f16 v[0:3], v[116:117], v[128:129], v[0:3]
	.loc	1 82 5                          ; 05_lds_padding_swizzle.py:82:5
	s_cbranch_scc1 .LBB0_1
; %bb.2:                                ; %._crit_edge
	.loc	1 99 15                         ; 05_lds_padding_swizzle.py:99:15
	s_lshl_b32 s0, s17, 3
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	s_nop 4
	v_cvt_f16_f32_e32 v64, v0
	.loc	1 99 15                         ; 05_lds_padding_swizzle.py:99:15
	v_and_or_b32 v0, s0, 16, v96
	.loc	1 101 22                        ; 05_lds_padding_swizzle.py:101:22
	s_mul_i32 s0, s18, s3
	.loc	1 101 14 is_stmt 0              ; 05_lds_padding_swizzle.py:101:14
	s_ashr_i32 s1, s0, 31
	s_lshl_b64 s[0:1], s[0:1], 1
	.loc	1 95 9 is_stmt 1                ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v60, v60
	v_cvt_f16_f32_e32 v61, v61
	.loc	1 101 14                        ; 05_lds_padding_swizzle.py:101:14
	s_add_u32 s2, s12, s0
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v62, v62
	v_cvt_f16_f32_e32 v63, v63
	.loc	1 101 14                        ; 05_lds_padding_swizzle.py:101:14
	s_addc_u32 s4, s13, s1
	s_ashr_i32 s17, s16, 31
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v56, v56
	v_cvt_f16_f32_e32 v57, v57
	.loc	1 100 15                        ; 05_lds_padding_swizzle.py:100:15
	v_and_b32_e32 v65, 28, v65
	.loc	1 101 14                        ; 05_lds_padding_swizzle.py:101:14
	s_lshl_b64 s[0:1], s[16:17], 1
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v58, v58
	v_cvt_f16_f32_e32 v59, v59
	v_cvt_f16_f32_e32 v66, v1
	.loc	1 99 15                         ; 05_lds_padding_swizzle.py:99:15
	v_or_b32_e32 v1, 32, v0
	v_or_b32_e32 v67, 64, v0
	v_or_b32_e32 v68, 0x60, v0
	.loc	1 100 15                        ; 05_lds_padding_swizzle.py:100:15
	v_or_b32_e32 v69, 32, v65
	v_or_b32_e32 v70, 64, v65
	v_or_b32_e32 v71, 0x60, v65
	.loc	1 101 14                        ; 05_lds_padding_swizzle.py:101:14
	s_add_u32 s16, s2, s0
	.loc	1 102 17                        ; 05_lds_padding_swizzle.py:102:17
	v_mul_lo_u32 v72, v0, s3
	.loc	1 103 15                        ; 05_lds_padding_swizzle.py:103:15
	v_cmp_gt_i32_e64 s[10:11], s14, v0
	.loc	1 103 40 is_stmt 0              ; 05_lds_padding_swizzle.py:103:40
	v_cmp_gt_i32_e64 s[6:7], s15, v65
	.loc	1 95 9 is_stmt 1                ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v52, v52
	v_cvt_f16_f32_e32 v53, v53
	.loc	1 101 14                        ; 05_lds_padding_swizzle.py:101:14
	s_addc_u32 s17, s4, s1
	.loc	1 102 17                        ; 05_lds_padding_swizzle.py:102:17
	v_mul_lo_u32 v73, v1, s3
	v_mul_lo_u32 v74, v67, s3
	v_mul_lo_u32 v75, v68, s3
	.loc	1 103 15                        ; 05_lds_padding_swizzle.py:103:15
	v_cmp_gt_i32_e64 s[12:13], s14, v1
	v_cmp_gt_i32_e64 s[8:9], s14, v67
	v_cmp_gt_i32_e32 vcc, s14, v68
	.loc	1 103 40 is_stmt 0              ; 05_lds_padding_swizzle.py:103:40
	v_cmp_gt_i32_e64 s[4:5], s15, v69
	v_cmp_gt_i32_e64 s[2:3], s15, v70
	v_cmp_gt_i32_e64 s[0:1], s15, v71
	.loc	1 104 5 is_stmt 1               ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v0, v60, v61
	v_add_lshl_u32 v60, v65, v72, 1
	v_bfrev_b32_e32 v61, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[14:15], s[10:11], s[6:7]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v54, v54
	v_cvt_f16_f32_e32 v55, v55
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	s_and_b32 s17, s17, 0xffff
	s_mov_b32 s19, 0x27000
	s_mov_b32 s18, 0x7ffffffe
	v_pack_b32_f16 v1, v62, v63
	v_cndmask_b32_e64 v60, v61, v60, s[14:15]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v48, v48
	v_cvt_f16_f32_e32 v49, v49
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v60, s[16:19], 0 offen
	v_pack_b32_f16 v0, v56, v57
	v_add_lshl_u32 v56, v69, v72, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[14:15], s[10:11], s[4:5]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v50, v50
	v_cvt_f16_f32_e32 v51, v51
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v58, v59
	v_cndmask_b32_e64 v56, v61, v56, s[14:15]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v44, v44
	v_cvt_f16_f32_e32 v45, v45
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v56, s[16:19], 0 offen
	v_pack_b32_f16 v0, v52, v53
	v_add_lshl_u32 v52, v70, v72, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[14:15], s[10:11], s[2:3]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v46, v46
	v_cvt_f16_f32_e32 v47, v47
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v54, v55
	v_cndmask_b32_e64 v52, v61, v52, s[14:15]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v40, v40
	v_cvt_f16_f32_e32 v41, v41
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v52, s[16:19], 0 offen
	v_pack_b32_f16 v0, v48, v49
	v_add_lshl_u32 v48, v71, v72, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[10:11], s[0:1]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v42, v42
	v_cvt_f16_f32_e32 v43, v43
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v50, v51
	v_cndmask_b32_e64 v48, v61, v48, s[10:11]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v36, v36
	v_cvt_f16_f32_e32 v37, v37
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v48, s[16:19], 0 offen
	v_pack_b32_f16 v0, v44, v45
	v_add_lshl_u32 v44, v73, v65, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[12:13], s[6:7]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v38, v38
	v_cvt_f16_f32_e32 v39, v39
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v46, v47
	v_cndmask_b32_e64 v44, v61, v44, s[10:11]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v33, v33
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v44, s[16:19], 0 offen
	v_pack_b32_f16 v0, v40, v41
	v_add_lshl_u32 v40, v69, v73, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[12:13], s[4:5]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v34, v34
	v_cvt_f16_f32_e32 v35, v35
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v42, v43
	v_cndmask_b32_e64 v40, v61, v40, s[10:11]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v16, v16
	v_cvt_f16_f32_e32 v17, v17
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v40, s[16:19], 0 offen
	v_pack_b32_f16 v0, v36, v37
	v_add_lshl_u32 v36, v70, v73, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[12:13], s[2:3]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v18, v18
	v_cvt_f16_f32_e32 v19, v19
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v38, v39
	v_cndmask_b32_e64 v36, v61, v36, s[10:11]
	buffer_store_dwordx2 v[0:1], v36, s[16:19], 0 offen
	v_pack_b32_f16 v0, v32, v33
	v_add_lshl_u32 v32, v71, v73, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[12:13], s[0:1]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v20, v20
	v_cvt_f16_f32_e32 v21, v21
	v_cvt_f16_f32_e32 v22, v22
	v_cvt_f16_f32_e32 v23, v23
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v34, v35
	v_cndmask_b32_e64 v32, v61, v32, s[10:11]
	buffer_store_dwordx2 v[0:1], v32, s[16:19], 0 offen
	v_pack_b32_f16 v0, v16, v17
	v_add_lshl_u32 v16, v74, v65, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[8:9], s[6:7]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v24, v24
	v_cvt_f16_f32_e32 v25, v25
	v_cvt_f16_f32_e32 v26, v26
	v_cvt_f16_f32_e32 v27, v27
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v18, v19
	v_cndmask_b32_e64 v16, v61, v16, s[10:11]
	buffer_store_dwordx2 v[0:1], v16, s[16:19], 0 offen
	v_add_lshl_u32 v16, v69, v74, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[8:9], s[4:5]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v28, v28
	v_cvt_f16_f32_e32 v29, v29
	v_cvt_f16_f32_e32 v30, v30
	v_cvt_f16_f32_e32 v31, v31
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v22, v23
	v_pack_b32_f16 v0, v20, v21
	v_cndmask_b32_e64 v16, v61, v16, s[10:11]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v12, v12
	v_cvt_f16_f32_e32 v13, v13
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v16, s[16:19], 0 offen
	v_add_lshl_u32 v16, v70, v74, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[10:11], s[8:9], s[2:3]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v14, v14
	v_cvt_f16_f32_e32 v15, v15
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v26, v27
	v_pack_b32_f16 v0, v24, v25
	v_cndmask_b32_e64 v16, v61, v16, s[10:11]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v9, v9
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v16, s[16:19], 0 offen
	v_add_lshl_u32 v16, v71, v74, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[8:9], s[8:9], s[0:1]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v10, v10
	v_cvt_f16_f32_e32 v11, v11
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v30, v31
	v_pack_b32_f16 v0, v28, v29
	v_cndmask_b32_e64 v16, v61, v16, s[8:9]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v4, v4
	v_cvt_f16_f32_e32 v5, v5
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v16, s[16:19], 0 offen
	v_pack_b32_f16 v0, v12, v13
	v_add_lshl_u32 v12, v75, v65, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[6:7], vcc, s[6:7]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v6, v6
	v_cvt_f16_f32_e32 v7, v7
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v14, v15
	v_cndmask_b32_e64 v12, v61, v12, s[6:7]
	.loc	1 95 9                          ; 05_lds_padding_swizzle.py:95:9
	v_cvt_f16_f32_e32 v2, v2
	v_cvt_f16_f32_e32 v3, v3
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	buffer_store_dwordx2 v[0:1], v12, s[16:19], 0 offen
	v_pack_b32_f16 v0, v8, v9
	v_add_lshl_u32 v8, v69, v75, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[4:5], vcc, s[4:5]
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v10, v11
	v_cndmask_b32_e64 v8, v61, v8, s[4:5]
	buffer_store_dwordx2 v[0:1], v8, s[16:19], 0 offen
	v_pack_b32_f16 v0, v4, v5
	v_add_lshl_u32 v4, v70, v75, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 s[2:3], vcc, s[2:3]
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v1, v6, v7
	v_cndmask_b32_e64 v4, v61, v4, s[2:3]
	buffer_store_dwordx2 v[0:1], v4, s[16:19], 0 offen
	v_pack_b32_f16 v1, v2, v3
	v_add_lshl_u32 v2, v71, v75, 1
	.loc	1 103 14                        ; 05_lds_padding_swizzle.py:103:14
	s_and_b64 vcc, vcc, s[0:1]
	.loc	1 104 5                         ; 05_lds_padding_swizzle.py:104:5
	v_pack_b32_f16 v0, v64, v66
	v_cndmask_b32_e32 v2, v61, v2, vcc
	buffer_store_dwordx2 v[0:1], v2, s[16:19], 0 offen
	.loc	1 10 1                          ; 05_lds_padding_swizzle.py:10:1
	s_endpgm
.Ltmp7:
.Lfunc_end0:
	.size	v3_lds_swizzling, .Lfunc_end0-v3_lds_swizzling
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel v3_lds_swizzling
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 320
		.amdhsa_user_sgpr_count 16
		.amdhsa_user_sgpr_dispatch_ptr 1
		.amdhsa_user_sgpr_queue_ptr 1
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 1
		.amdhsa_user_sgpr_kernarg_preload_length 8
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 130
		.amdhsa_next_free_sgpr 35
		.amdhsa_accum_offset 132
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_xnack_mask 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
                                        ; -- End function
	.set .Lv3_lds_swizzling.num_vgpr, 130
	.set .Lv3_lds_swizzling.num_agpr, 0
	.set .Lv3_lds_swizzling.numbered_sgpr, 35
	.set .Lv3_lds_swizzling.num_named_barrier, 0
	.set .Lv3_lds_swizzling.private_seg_size, 0
	.set .Lv3_lds_swizzling.uses_vcc, 1
	.set .Lv3_lds_swizzling.uses_flat_scratch, 0
	.set .Lv3_lds_swizzling.has_dyn_sized_stack, 0
	.set .Lv3_lds_swizzling.has_recursion, 0
	.set .Lv3_lds_swizzling.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 3268
; TotalNumSgprs: 41
; NumVgprs: 130
; NumAgprs: 0
; TotalNumVgprs: 130
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 5
; VGPRBlocks: 16
; NumSGPRsForWavesPerEU: 41
; NumVGPRsForWavesPerEU: 130
; AccumOffset: 132
; Occupancy: 3
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 16
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 32
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.text
	.section	.debug_abbrev,"",@progbits
	.byte	1                               ; Abbreviation Code
	.byte	17                              ; DW_TAG_compile_unit
	.byte	1                               ; DW_CHILDREN_yes
	.byte	37                              ; DW_AT_producer
	.byte	14                              ; DW_FORM_strp
	.byte	19                              ; DW_AT_language
	.byte	5                               ; DW_FORM_data2
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	16                              ; DW_AT_stmt_list
	.byte	23                              ; DW_FORM_sec_offset
	.byte	27                              ; DW_AT_comp_dir
	.byte	14                              ; DW_FORM_strp
	.ascii	"\341\177"                      ; DW_AT_APPLE_optimized
	.byte	25                              ; DW_FORM_flag_present
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	2                               ; Abbreviation Code
	.byte	46                              ; DW_TAG_subprogram
	.byte	0                               ; DW_CHILDREN_no
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	32                              ; DW_AT_inline
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	3                               ; Abbreviation Code
	.byte	46                              ; DW_TAG_subprogram
	.byte	1                               ; DW_CHILDREN_yes
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	4                               ; Abbreviation Code
	.byte	29                              ; DW_TAG_inlined_subroutine
	.byte	0                               ; DW_CHILDREN_no
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	88                              ; DW_AT_call_file
	.byte	11                              ; DW_FORM_data1
	.byte	89                              ; DW_AT_call_line
	.byte	11                              ; DW_FORM_data1
	.byte	87                              ; DW_AT_call_column
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	5                               ; Abbreviation Code
	.byte	29                              ; DW_TAG_inlined_subroutine
	.byte	0                               ; DW_CHILDREN_no
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	85                              ; DW_AT_ranges
	.byte	23                              ; DW_FORM_sec_offset
	.byte	88                              ; DW_AT_call_file
	.byte	11                              ; DW_FORM_data1
	.byte	89                              ; DW_AT_call_line
	.byte	11                              ; DW_FORM_data1
	.byte	87                              ; DW_AT_call_column
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info,"",@progbits
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x58 DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
                                        ; DW_AT_APPLE_optimized
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
	.byte	2                               ; Abbrev [2] 0x2a:0x6 DW_TAG_subprogram
	.long	.Linfo_string3                  ; DW_AT_name
	.byte	1                               ; DW_AT_inline
	.byte	3                               ; Abbrev [3] 0x30:0x32 DW_TAG_subprogram
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
	.long	42                              ; DW_AT_abstract_origin
	.byte	4                               ; Abbrev [4] 0x41:0x14 DW_TAG_inlined_subroutine
	.long	42                              ; DW_AT_abstract_origin
	.quad	.Ltmp1                          ; DW_AT_low_pc
	.long	.Ltmp2-.Ltmp1                   ; DW_AT_high_pc
	.byte	1                               ; DW_AT_call_file
	.byte	29                              ; DW_AT_call_line
	.byte	17                              ; DW_AT_call_column
	.byte	5                               ; Abbrev [5] 0x55:0xc DW_TAG_inlined_subroutine
	.long	42                              ; DW_AT_abstract_origin
	.long	.Ldebug_ranges0                 ; DW_AT_ranges
	.byte	1                               ; DW_AT_call_file
	.byte	79                              ; DW_AT_call_line
	.byte	16                              ; DW_AT_call_column
	.byte	0                               ; End Of Children Mark
	.byte	0                               ; End Of Children Mark
.Ldebug_info_end0:
	.section	.debug_ranges,"",@progbits
.Ldebug_ranges0:
	.quad	.Ltmp3-.Lfunc_begin0
	.quad	.Ltmp4-.Lfunc_begin0
	.quad	.Ltmp5-.Lfunc_begin0
	.quad	.Ltmp6-.Lfunc_begin0
	.quad	0
	.quad	0
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.asciz	"triton"                        ; string offset=0 ; triton
.Linfo_string1:
	.asciz	"05_lds_padding_swizzle.py"     ; string offset=7 ; 05_lds_padding_swizzle.py
.Linfo_string2:
	.asciz	"/root"                         ; string offset=33 ; /root
.Linfo_string3:
	.asciz	"v3_lds_swizzling"              ; string offset=39 ; v3_lds_swizzling
	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .offset:         64
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         68
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         72
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         76
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         78
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         80
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         82
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         84
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         86
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         104
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         112
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         120
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         128
        .size:           2
        .value_kind:     hidden_grid_dims
      - .offset:         144
        .size:           8
        .value_kind:     hidden_hostcall_buffer
      - .offset:         152
        .size:           8
        .value_kind:     hidden_multigrid_sync_arg
      - .offset:         160
        .size:           8
        .value_kind:     hidden_heap_v1
      - .offset:         168
        .size:           8
        .value_kind:     hidden_default_queue
      - .offset:         176
        .size:           8
        .value_kind:     hidden_completion_action
      - .offset:         184
        .size:           4
        .value_kind:     hidden_dynamic_lds_size
      - .offset:         264
        .size:           8
        .value_kind:     hidden_queue_ptr
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 320
    .max_flat_workgroup_size: 256
    .name:           v3_lds_swizzling
    .private_segment_fixed_size: 0
    .sgpr_count:     41
    .sgpr_spill_count: 0
    .symbol:         v3_lds_swizzling.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     130
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgpu9.42-amd-amdhsa-unknown-gfx942
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line,"",@progbits
.Lline_table_start0:
