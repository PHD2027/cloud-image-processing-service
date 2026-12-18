if svd_image is not None:
            results.append(("Wavelet + SVD", svd_image))

        st.subheader("Quality measurements")
        metric_columns = st.columns(len(results))

        for column, (name, result_image) in zip(metric_columns, results):
            mse_value = calculate_mse(original, result_image)
            psnr_value = calculate_psnr(mse_value)

            with column:
                st.markdown(f"**{name}**")
                st.metric("MSE", f"{mse_value:.6f}")

                if np.isinf(psnr_value):
                    st.metric("PSNR", "Infinite")
                else:
                    st.metric("PSNR", f"{psnr_value:.2f} dB")

        # Processing parameters
        st.subheader("Processing parameters")
        st.write("Wavelet: Haar (db1)")
        st.write("Wavelet decomposition level: 1")
        st.write(f"Estimated noise sigma: {estimated_sigma:.6f}")
        st.write(f"Wavelet threshold: {threshold:.6f}")
        if rank is not None:
            st.write(f"SVD rank k: {rank}")
        st.write(f"Image dimensions: {original.shape}")

        st.caption(
            "SVD is applied to the Wavelet-denoised image. "
            "The selected rank k controls how many singular "
            "components are retained."
        )

    except Exception as exc:
        st.error(f"The image could not be processed: {exc}")
else:
    st.info("Upload an image to begin.")
